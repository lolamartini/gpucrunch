"""Take turns on one computer: CPU, memory, disk and GPU leases shared by every process.

    gpucrunch status
    gpucrunch run --cpu 1 --mem 1 -- python3 search.py
    gpucrunch run --cpu 4 --mem 5 --disk -- make -j4
    gpucrunch run --gpu -- python3 train.py

A lease is a set of locked files (flock). The kernel frees a lock when the last process holding it
ends, so a crashed or cancelled job never leaves the machine reserved, and there is no service to
keep running. The files can be locked through a read-only mount, so sandboxes and containers on one
machine can share them. Standard library only: this file also runs alone, `python3 share.py status`.

The locks and the limits are in one shared folder: $GPUCRUNCH_HOME, or ~/.local/share/gpucrunch.
"""
import argparse, contextlib, errno, functools, json, os, random, signal, subprocess, sys, tempfile, time

try:
    import fcntl
except ImportError:
    raise ImportError("gpucrunch runs on Linux, and on Windows inside WSL 2") from None

MARGIN_GB = 0.5  # left free on top of what a job asks for
KINDS = ("cpu", "mem", "disk", "gpu")


def home():
    return os.environ.get("GPUCRUNCH_HOME") or os.path.join(
        os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share"), "gpucrunch")


def init(cpu=None, mem=None, disk=1, gpu=1):
    """Make the shared folder if it is not there. By default, half the logical cores and two thirds of the memory."""
    d = home()
    cfg = {"cpu": cpu or max(1, (os.cpu_count() or 2) // 2), "mem_gb": mem or max(1, int(meminfo()["MemTotal"] * 2 / 3)),
           "disk": disk, "gpu": gpu}
    os.makedirs(os.path.join(d, "locks"), exist_ok=True)
    path = os.path.join(d, "config.json")
    if not os.path.exists(path):
        fd, tmp = tempfile.mkstemp(dir=d)
        with os.fdopen(fd, "w") as f:
            json.dump(cfg, f, indent=2)
        os.chmod(tmp, 0o644)
        with contextlib.suppress(FileExistsError):  # another process was first: its limits count
            os.link(tmp, path)
        os.unlink(tmp)
    with open(path) as f:
        cfg = json.load(f)
    for name in [f"{k}{i}" for k in KINDS for i in range(cfg["mem_gb" if k == "mem" else k])] + ["gpu.turn", "host.turn"]:
        os.close(os.open(os.path.join(d, "locks", name), os.O_CREAT | os.O_RDONLY, 0o644))
    return cfg


@functools.lru_cache(maxsize=None)
def _config(d):
    try:
        with open(os.path.join(d, "config.json")) as f:
            cfg = json.load(f)
        if os.path.exists(os.path.join(d, "locks", "host.turn")):
            return cfg
    except FileNotFoundError:
        pass
    try:
        return init()
    except OSError as e:
        raise RuntimeError(f"cannot set up the shared folder {d}: {e}. Set GPUCRUNCH_HOME, or run `gpucrunch init` where it can be written.") from None


def config():
    return _config(home())


def slots():
    c = config()
    return {k: c["mem_gb" if k == "mem" else k] for k in KINDS}


class Busy(Exception):
    """The lease could not be had in the time allowed."""


def _open(name):
    return os.open(os.path.join(home(), "locks", name), os.O_RDONLY | os.O_CLOEXEC)


def _try(name, mode=fcntl.LOCK_EX):
    """The locked descriptor, or None if another process holds it."""
    fd = _open(name)
    try:
        fcntl.flock(fd, mode | fcntl.LOCK_NB)
        return fd
    except OSError as e:
        os.close(fd)
        if e.errno in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES):
            return None
        raise


def meminfo():
    out = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":")
            out[k] = int(v.split()[0]) / 1048576  # GB
    return out


def _pressure(kind):
    """Percent of the last 10 s in which every task was stalled on `kind`; None if unknown."""
    try:
        with open(f"/proc/pressure/{kind}") as f:
            for line in f:
                if line.startswith("full"):
                    return float(line.split("avg10=")[1].split()[0])
    except (OSError, IndexError, ValueError):
        pass
    return None


def _blocked_by_machine(cpu, mem):
    """Work that took no lease still counts: look at the machine itself."""
    if mem and meminfo()["MemAvailable"] < mem + MARGIN_GB:
        return f"only {meminfo()['MemAvailable']:.1f} GB of memory available"
    if cpu and os.getloadavg()[0] > 1.5 * slots()["cpu"]:
        return f"load average {os.getloadavg()[0]:.0f}"
    return None


class Lease:
    def __init__(self):
        self.fds = []
        self.cpu_slots = []

    def release(self):
        while self.fds:
            os.close(self.fds.pop())


def acquire(cpu=0, mem=0, disk=0, gpu=0, wait=None, quiet=False):
    """Lock the slots asked for, waiting up to `wait` seconds (None: as long as it takes).

    GPU first, then the host slots; whoever is at the head of a queue (`*.turn`) is the only one
    collecting slots from it. So big requests are not starved and two requests cannot deadlock.
    """
    have = slots()
    for k, n in (("cpu", cpu), ("mem", mem), ("disk", disk), ("gpu", gpu)):
        if n < 0 or n > have[k]:
            raise ValueError(f"{k}={n}: this machine shares {have[k]}. {config().get('too_big', 'Ask for less.')}")
    deadline = None if wait is None else time.monotonic() + wait
    lease, said = Lease(), 0.0

    def pause(why):
        nonlocal said
        now = time.monotonic()
        if deadline is not None and now >= deadline:
            raise Busy(why)
        if not quiet and now - said > 60:
            print(f"[gpucrunch] waiting: {why}", file=sys.stderr, flush=True)
            said = now
        time.sleep(random.uniform(0.1, 0.4))

    def queue(turn, wants, check):
        while (t := _try(turn)) is None:
            pause("another job is ahead in the queue")
        try:
            for kind, n in wants:
                got = 0
                while got < n:
                    for s in range(have[kind]):
                        if got < n and (fd := _try(f"{kind}{s}")) is not None:
                            lease.fds.append(fd)
                            got += 1
                            if kind == "cpu":
                                lease.cpu_slots.append(s)
                    if got < n:
                        pause(f"{kind} is in use ({got} of {n} free so far)")
            while (why := check()) is not None:
                pause(why)
        finally:
            os.close(t)

    try:
        if gpu:
            queue("gpu.turn", [("gpu", gpu)], lambda: None)
        if cpu or mem or disk:
            queue("host.turn", [("mem", mem), ("cpu", cpu), ("disk", disk)], lambda: _blocked_by_machine(cpu, mem))
    except BaseException:
        lease.release()
        raise
    return lease


_gpu_depth = 0


def gpu_held():
    return _gpu_depth > 0 or os.environ.get("GPUCRUNCH_GPU_LEASE") == "1"


@contextlib.contextmanager
def gpu(wait=None):
    """Hold the GPU for your own CuPy or PyTorch code. gpucrunch's functions take it by themselves."""
    global _gpu_depth
    lease = None if gpu_held() else acquire(gpu=1, wait=wait)
    _gpu_depth += 1
    try:
        yield
    finally:
        _gpu_depth -= 1
        if lease:
            lease.release()


def _anon_gb(pgid):
    """Private memory of every process in the group (shared file pages do not count)."""
    total = 0
    for p in filter(str.isdigit, os.listdir("/proc")):
        try:
            with open(f"/proc/{p}/stat") as f:
                if int(f.read().rsplit(")", 1)[1].split()[2]) != pgid:
                    continue
            with open(f"/proc/{p}/status") as f:
                for line in f:
                    if line.startswith("RssAnon"):
                        total += int(line.split()[1])
        except (OSError, IndexError, ValueError):
            pass
    return total / 1048576


def run(cmd, cpu=1, mem=1, disk=0, gpu=0, wait=None):
    lease = acquire(cpu, mem, disk, gpu, wait)
    env = dict(os.environ)
    if cpu:
        # numerical libraries start a thread per core unless told otherwise
        for k in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "RAYON"):
            env[f"{k}_NUM_THREADS"] = str(cpu)
        env["LEAN_NUM_THREADS"] = str(cpu)
    if gpu:
        env["GPUCRUNCH_GPU_LEASE"] = "1"
    n_logical = os.cpu_count() or 1
    per = max(1, n_logical // slots()["cpu"])
    cores = {c for s in lease.cpu_slots for c in range(s * per, (s + 1) * per) if c < n_logical}

    def child():
        os.setpgid(0, 0)
        os.nice(19)
        if cores:
            try:
                os.sched_setaffinity(0, cores)
            except OSError:
                pass

    try:
        # the child inherits the locked files, so the lease lasts as long as the job really does
        p = subprocess.Popen(cmd, env=env, pass_fds=lease.fds, preexec_fn=child)
    except OSError as e:
        lease.release()
        print(f"[gpucrunch] could not start {cmd[0]}: {e}", file=sys.stderr)
        return 127
    lease.release()

    def stop(sig, _frame):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(p.pid, sig)

    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, stop)
    warned = False
    while True:
        try:
            code = p.wait(timeout=2)
            return code if code >= 0 else 128 - code
        except subprocess.TimeoutExpired:
            pass
        if not mem:
            continue
        used = _anon_gb(p.pid)
        if used > mem and not warned:
            warned = True
            print(f"[gpucrunch] this job uses {used:.1f} GB but asked for {mem}; ask for more next time", file=sys.stderr, flush=True)
        if used > 1.5 * mem and meminfo()["MemAvailable"] < 0.7:
            print(f"[gpucrunch] stopped: {used:.1f} GB used, {mem} asked for, and the machine is out of memory", file=sys.stderr, flush=True)
            stop(signal.SIGKILL, None)


def in_use():
    out = {}
    for kind, n in slots().items():
        busy = 0
        for s in range(n):
            fd = _try(f"{kind}{s}", fcntl.LOCK_SH)
            if fd is None:
                busy += 1
            else:
                os.close(fd)
        out[kind] = busy
    return out


def status():
    u, m, have = in_use(), meminfo(), slots()
    print(f"leases in use: cpu {u['cpu']}/{have['cpu']}   mem {u['mem']}/{have['mem']} GB   "
          f"disk {u['disk']}/{have['disk']}   gpu {u['gpu']}/{have['gpu']}")
    print(f"machine: load {os.getloadavg()[0]:.1f}   memory available {m['MemAvailable']:.1f} of {m['MemTotal']:.1f} GB   "
          f"swap used {m['SwapTotal'] - m['SwapFree']:.1f} GB")
    stall = {k: _pressure(k) for k in ("memory", "io")}
    if any(v is not None and v > 10 for v in stall.values()):
        print(f"STALLING: everything waits on memory {stall['memory']}%, disk {stall['io']}% of the time. Start nothing on the CPU.")
    for exe in ("/usr/lib/wsl/lib/nvidia-smi", "nvidia-smi"):
        try:
            q = subprocess.run([exe, "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
                               capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if q.returncode == 0:
            print("gpu: " + q.stdout.strip())
            break
    else:
        print("gpu: nvidia-smi does not run here (CUDA may still work: try gpucrunch.info())")
    if not u["gpu"]:
        print(config().get("gpu_free", "The GPU is free."))


def main():
    ap = argparse.ArgumentParser(prog="gpucrunch", description="Take turns on this computer")
    sub = ap.add_subparsers(dest="do", required=True)
    sub.add_parser("status", help="what is in use now")
    i = sub.add_parser("init", help="set the limits, before first use (later, edit config.json and run it again)")
    i.add_argument("--cpu", type=int, help="cores to share (default: half the logical cores)")
    i.add_argument("--mem", type=int, help="GB of memory to share (default: two thirds)")
    i.add_argument("--disk", type=int, default=1, help="heavy disk jobs at once (default 1)")
    i.add_argument("--gpu", type=int, default=1, help="GPU jobs at once (default 1; 0 without a GPU)")
    r = sub.add_parser("run", help="run a command under a lease, waiting for room first")
    r.add_argument("--cpu", type=int, default=1, help="cores (default 1)")
    r.add_argument("--mem", type=int, default=1, help="GB of memory (default 1)")
    r.add_argument("--disk", action="store_true", help="heavy disk use: downloads, unpacking, big builds")
    r.add_argument("--gpu", action="store_true", help="hold the GPU for the whole command")
    r.add_argument("--wait", type=float, help="give up after this many seconds (exit code 75)")
    r.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    if a.do == "init":
        print(f"{home()}: {json.dumps(init(a.cpu, a.mem, a.disk, a.gpu))}")
        return 0
    if a.do == "status":
        return status()
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if not cmd:
        ap.error("give a command after --")
    try:
        return run(cmd, a.cpu, a.mem, int(a.disk), int(a.gpu), a.wait)
    except Busy as e:
        print(f"[gpucrunch] no room yet: {e}", file=sys.stderr)
        return 75
    except ValueError as e:
        print(f"[gpucrunch] {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
