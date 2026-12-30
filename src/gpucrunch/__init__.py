"""gpucrunch: big loops on an NVIDIA GPU, in f32, f64, df64 (~14 digits) or qf128 (~28 digits).

    import gpucrunch
    gpucrunch.search(10**10, "return i % 7 == 3 && popcount(i) == 20;")

`body` is C++ run once for each index i = 0 .. n-1 (u64). See README.md for the guide.
Every call waits its turn for the GPU, cuts the work into short launches, and lets other processes
in between launches.
"""
import os
import sys
import tempfile
import time
from fractions import Fraction

import numpy as np

from . import share
from .share import gpu  # noqa: F401  (with gpucrunch.gpu(): your own CuPy or PyTorch code)

__version__ = "0.1.0"
__all__ = ["search", "minimize", "mean", "map", "words", "exact", "to_f64", "literal", "info", "gpu", "df64", "qf128", "EPS"]

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("CUPY_CACHE_DIR", os.path.join(tempfile.gettempdir(), "gpucrunch-cupy-cache"))

df64 = np.dtype([("w", "<f4", (2,))])
qf128 = np.dtype([("w", "<f4", (4,))])
WORDS = {"df64": 2, "qf128": 4}
EPS = {"f32": 2.0**-24, "f64": 2.0**-53, "df64": 2.0**-48, "qf128": 2.0**-96}
_REAL = {"f32": ("float", np.dtype("<f4")), "f64": ("double", np.dtype("<f8")), "df64": ("df64", df64), "qf128": ("qf128", qf128)}
_CTYPE = {"<f4": "float", "<f8": "double", "<i4": "int", "<u4": "u32", "<i8": "i64", "<u8": "u64", "|u1": "u8", "|b1": "bool"}

LAUNCH_S = 0.15  # aim for launches this long: Windows resets a GPU that is busy for ~2 s
TURN_S = 20.0  # then let another process have the GPU
STRIPS = 1 << 16
_PIO2 = Fraction("1.5707963267948966192313216916397514420985846996875529")
_LN2 = Fraction("0.6931471805599453094172321214581765680755001343602553")


# ------------------------------------------------------------------ numbers in and out
def _split(x, k):
    """k floats whose exact sum is x to k*24 bits."""
    if not isinstance(x, Fraction):
        x = Fraction(x) if isinstance(x, (int, float, str)) else Fraction(*x.as_integer_ratio()) if hasattr(x, "as_integer_ratio") else _from_mpf(x)
    if abs(x) > 3.4e38:
        raise OverflowError("df64 and qf128 have the range of a float: |x| < 3.4e38. Rescale the problem.")
    out = []
    for _ in range(k):
        w = float(np.float32(float(x)))
        out.append(w)
        x -= Fraction(w)
    return out


def _from_mpf(x):
    man, ex = x.man_exp  # mpmath
    return Fraction(int(man)) * Fraction(2) ** int(ex)


def words(values, real="qf128"):
    """An array of df64 or qf128 from ints, floats, Fractions, decimal strings, or mpmath numbers.

    A Python float brings its own error: words(["0.1"]) is 1/10 to 28 digits, words([0.1]) is not.
    """
    k, dt = WORDS[real], _REAL[real][1]
    a = np.asarray(values)
    if a.dtype.kind == "f":
        if np.any(np.abs(a[np.isfinite(a)]) > 3.4e38):
            raise OverflowError("df64 and qf128 have the range of a float: |x| < 3.4e38. Rescale the problem.")
        r = a.astype(np.float64).ravel()
        w = np.zeros((r.size, k), np.float32)
        for j in range(k):
            w[:, j] = r
            r = r - w[:, j].astype(np.float64)
        shape = a.shape
    else:
        flat = list(values) if not isinstance(values, np.ndarray) else values.ravel().tolist()
        w = np.array([_split(v, k) for v in flat], np.float32).reshape(-1, k)
        shape = (len(flat),)
    return w.copy().view(dt).reshape(shape)


def exact(a):
    """df64 or qf128 values as exact Fractions (a list; one Fraction for a single value)."""
    a = np.asarray(a)
    out = [sum((Fraction(float(w)) for w in row), Fraction(0)) for row in a["w"].reshape(-1, a.dtype["w"].shape[0])]
    return out[0] if a.ndim == 0 else out


def to_f64(a):
    """df64 or qf128 values rounded to float64."""
    w = np.asarray(a)["w"].astype(np.float64)
    s = w[..., -1]
    for j in range(w.shape[-1] - 2, -1, -1):
        s = s + w[..., j]
    return s


def literal(x, real="qf128"):
    """C++ text for the constant x at full precision, to paste into a body."""
    if real in WORDS:
        return f"{real}(" + ", ".join(f"{float(w).hex()}f" for w in _split(x, WORDS[real])) + ")"
    v = float(np.float32(float(Fraction(x)))) if real == "f32" else float(Fraction(x))
    return v.hex() + ("f" if real == "f32" else "")


# ------------------------------------------------------------------ kernels
def _cupy():
    try:
        import cupy
    except ImportError:
        raise ImportError(
            share.config().get("install", 'gpucrunch needs CuPy for the GPU: pip install "gpucrunch[cuda13]" (or [cuda12] for an older driver)')
        ) from None
    return cupy


def info():
    """The GPU, its memory, and whether it can be used from here."""
    cp = _cupy()
    p = cp.cuda.runtime.getDeviceProperties(0)
    free, total = cp.cuda.runtime.memGetInfo()
    return {"name": p["name"].decode(), "free_gb": round(free / 2**30, 2), "total_gb": round(total / 2**30, 2)}


def _header():
    with open(os.path.join(HERE, "multiword.h")) as f:
        h = f.read()
    for name, v in (("GL_PIO2_WORDS", _PIO2), ("GL_LN2_WORDS", _LN2)):
        h = h.replace(name, ", ".join(f"{w.hex()}f" for w in _split(v, 4)))
    return h


_cache = {}


def _build(real, ret, body, inputs, outputs, params, helpers, wrapper):
    """Compile body as `ret gl_body(i, inputs, params, outputs)` inside `wrapper`."""
    ctype = _REAL[real][0]
    decl, call, kdecl, kcall = [], [], [], []
    for name, a in inputs.items():
        t = "df64" if a.dtype == df64 else "qf128" if a.dtype == qf128 else _CTYPE.get(a.dtype.str)
        if t is None:
            raise TypeError(f"input '{name}' is {a.dtype}: use float32/64, int32/64, uint32/64, uint8, bool, or gpucrunch.words(...)")
        decl.append(f"const {t} *{name}")
        kdecl.append(f"const {t} *{name}")
        kcall.append(name)
    for name, v in params.items():
        t = "double" if isinstance(v, (float, np.floating)) else "i64" if isinstance(v, (bool, int, np.integer)) else None
        if t is None:
            raise TypeError(f"param '{name}' must be an int or a float; paste gpucrunch.literal(...) for a high-precision constant")
        decl.append(f"{t} {name}")
        kdecl.append(f"{t} {name}")
        kcall.append(name)
    for name, (t, _) in outputs.items():
        decl.append(f"{t} &{name}")
        call.append(name)
    src = "\n".join([
        _header(),
        f"typedef {ctype} real;",
        "GL real ratio(i64 a, i64 b) { return gl_ratio<real>(a, b); }",
        "GL int popcount(u64 x) { return __popcll(x); }",
        helpers,
        f"__device__ {ret} gl_body(u64 i{''.join(', ' + d for d in decl)}) {{",
        '#line 1 "body"',
        body,
        "}",
        wrapper.replace("$DECL", "".join(", " + d for d in kdecl)).replace("$ARGS", "".join(", " + c for c in kcall)),
    ])
    if src not in _cache:
        cp = _cupy()
        try:
            _cache[src] = cp.RawModule(code=src, options=("-fmad=false", "-std=c++17")).get_function("gl_main")
            _cache[src].kernel  # compiled now, not at the first launch
        except cp.cuda.compiler.CompileException as e:
            lines = [s for s in str(e).splitlines() if "error" in s or "body(" in s]
            raise SyntaxError("the kernel did not compile:\n" + "\n".join(lines[:20] or [str(e)[:2000]])) from None
    return _cache[src]


class _Turns:
    """Holds the GPU, and lets go of it between launches every TURN_S seconds."""

    def __enter__(self):
        self.own = not share.gpu_held()
        self._take()
        return self

    def _take(self):
        self.lease = share.acquire(gpu=1) if self.own else None
        self.since = time.monotonic()

    def between(self):
        if self.own and time.monotonic() - self.since > TURN_S:
            self.lease.release()
            time.sleep(0.5)  # longer than a waiting process's retry interval
            self._take()

    def __exit__(self, *_):
        try:
            import cupy as cp
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
        finally:
            if self.lease:
                self.lease.release()


def _upload(cp, inputs):
    need, free = sum(a.nbytes for a in inputs.values()), cp.cuda.runtime.memGetInfo()[0]
    if need > 0.8 * free:
        raise MemoryError(f"the inputs take {need / 2**30:.1f} GB and the GPU has {free / 2**30:.1f} GB free: split them")
    out = []
    for a in inputs.values():
        a = np.ascontiguousarray(a)
        out.append(cp.asarray(a.view(np.uint8).reshape(-1) if a.dtype.names else a))
    return out


def _params(params):
    return [np.float64(v) if isinstance(v, (float, np.floating)) else np.int64(v) for v in params.values()]


def _chunks(n, start, cap, launch, progress, quantum=1):
    """Call launch(first, count) over start .. n-1, sizing count so that a launch takes LAUNCH_S."""
    count, t0, said, first = min(cap, max(quantum, 1 << 16)), time.monotonic(), time.monotonic(), start
    with _Turns() as turns:
        launch.setup()
        while first < n:
            c = min(count, n - first)
            t = time.monotonic()
            stop = launch(first, c)
            dt = max(time.monotonic() - t, 1e-6)
            first += c
            if stop:
                break
            count = int(min(cap, max(quantum, c * min(4.0, max(0.1, LAUNCH_S / dt)))))
            now = time.monotonic()
            if progress and now - said > 10:
                left = (now - t0) * (n - first) / (first - start)
                print(f"[gpucrunch] {(first - start) / (n - start):.1%}, about {left:.0f} s left", file=sys.stderr, flush=True)
                said = now
            turns.between()
    return first


def _check(n, start):
    if not 0 <= start <= n < 2**63:
        raise ValueError("need 0 <= start <= n < 2^63")


def map(n, body, outputs=None, inputs=None, params=None, real="f32", helpers="", start=0, progress=True):
    """Run body for each i and return its outputs as arrays of length n - start.

    outputs: {"y": "real"} by default; types real, f32, f64, df64, qf128, i32, u32, i64, u64, u8.
    In the body, assign them: y = sqrt(real(i));
    """
    _check(n, start)
    cp, inputs, params = _cupy(), {k: np.asarray(v) for k, v in (inputs or {}).items()}, params or {}
    types = {"i32": ("int", np.dtype("<i4")), "u32": ("u32", np.dtype("<u4")), "i64": ("i64", np.dtype("<i8")),
             "u64": ("u64", np.dtype("<u8")), "u8": ("u8", np.dtype("u1")), "real": _REAL[real], **_REAL}
    outs = {k: types[t] for k, t in (outputs or {"y": "real"}).items()}
    odecl = "".join(f", {t} *gl_o_{k}" for k, (t, _) in outs.items())
    wrapper = f"""
extern "C" __global__ void gl_main(u64 gl_first, u64 gl_count{odecl}$DECL) {{
    u64 gl_k = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (gl_k >= gl_count) return;
    gl_body(gl_first + gl_k$ARGS{''.join(f', gl_o_{k}[gl_k]' for k in outs)});
}}"""
    fn = _build(real, "void", body, inputs, outs, params, helpers, wrapper)
    result = {k: np.empty(n - start, dt) for k, (_, dt) in outs.items()}
    cap = max(1, min(1 << 30, (256 << 20) // sum(dt.itemsize for _, dt in outs.values())))

    class Launch:
        def setup(self):
            self.args = _upload(cp, inputs) + _params(params)

        def __call__(self, first, c):
            dev = [cp.empty(c * dt.itemsize, cp.uint8) for _, dt in outs.values()]
            fn(((c + 255) // 256,), (256,), [np.uint64(first), np.uint64(c), *dev, *self.args])
            for d, (k, (_, dt)) in zip(dev, outs.items()):
                result[k][first - start:first - start + c] = cp.asnumpy(d).view(dt)

    _chunks(n, start, cap, Launch(), progress)
    return result["y"] if list(result) == ["y"] else result


def search(n, body, inputs=None, params=None, real="f32", helpers="", start=0, max_hits=100_000, stop_at=None, progress=True):
    """Count the i for which body returns true, and list them.

    Returns {"count", "hits", "complete", "searched_to"}. `count` is right even when there are more than
    max_hits; `hits` then holds only some of them and `complete` is False. stop_at=1 ends soon after a hit.
    """
    _check(n, start)
    cp, inputs, params = _cupy(), {k: np.asarray(v) for k, v in (inputs or {}).items()}, params or {}
    wrapper = """
extern "C" __global__ void gl_main(u64 gl_first, u64 gl_count, u64 gl_max, u64 *gl_n, u64 *gl_hits$DECL) {
    u64 gl_k = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (gl_k >= gl_count) return;
    if (gl_body(gl_first + gl_k$ARGS)) {
        u64 at = atomicAdd(gl_n, 1ull);
        if (at < gl_max) gl_hits[at] = gl_first + gl_k;
    }
}"""
    fn = _build(real, "bool", body, inputs, {}, params, helpers, wrapper)
    total, found = 0, []

    class Launch:
        def setup(self):
            self.args = _upload(cp, inputs) + _params(params)
            self.hits = cp.empty(max_hits, cp.uint64)

        def __call__(self, first, c):
            nonlocal total
            cnt = cp.zeros(1, cp.uint64)
            room = max_hits - sum(len(f) for f in found)
            fn(((c + 255) // 256,), (256,), [np.uint64(first), np.uint64(c), np.uint64(room), cnt, self.hits, *self.args])
            m = int(cnt[0])
            total += m
            if m and room:
                found.append(np.sort(cp.asnumpy(self.hits[: min(m, room)])))
            return stop_at is not None and total >= stop_at

    end = _chunks(n, start, 1 << 30, Launch(), progress)
    hits = np.concatenate(found) if found else np.empty(0, np.uint64)
    return {"count": total, "hits": hits, "complete": len(hits) == total, "searched_to": end}


def _strips(n, body, inputs, params, real, helpers, start, progress, state, step, store, dtypes, fold):
    """Each of STRIPS threads runs over many i and writes one record, which `fold` adds up on the host."""
    _check(n, start)
    cp, inputs, params = _cupy(), {k: np.asarray(v) for k, v in (inputs or {}).items()}, params or {}
    odecl = "".join(f", {t} *gl_o{j}" for j, (t, _) in enumerate(dtypes))
    wrapper = f"""
extern "C" __global__ void gl_main(u64 gl_first, u64 gl_count{odecl}$DECL) {{
    u64 gl_t = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    {state}
    for (u64 gl_k = gl_t; gl_k < gl_count; gl_k += {STRIPS}ull) {{
        u64 gl_i = gl_first + gl_k;
        real gl_v = gl_body(gl_i$ARGS);
        {step}
    }}
    {store}
}}"""
    fn = _build(real, "real", body, inputs, {}, params, helpers, wrapper)

    class Launch:
        def setup(self):
            self.args = _upload(cp, inputs) + _params(params)
            self.dev = [cp.empty(STRIPS * dt.itemsize, cp.uint8) for _, dt in dtypes]

        def __call__(self, first, c):
            fn((STRIPS // 256,), (256,), [np.uint64(first), np.uint64(c), *self.dev, *self.args])
            fold(*[cp.asnumpy(d).view(dt) for d, (_, dt) in zip(self.dev, dtypes)])

    _chunks(n, start, 1 << 40, Launch(), progress, quantum=STRIPS)


def minimize(n, body, inputs=None, params=None, real="f64", helpers="", start=0, progress=True):
    """The smallest value body returns over all i, and the first i that gives it (NaNs are skipped).

    Returns {"value", "index"}; value is a float, or a Fraction for df64 and qf128. Negate for a maximum.
    """
    best = {"value": None, "index": None}
    conv = (lambda v: exact(v)) if real in WORDS else float

    def fold(vals, idx):
        ok = idx != np.uint64(2**64 - 1)
        if not ok.any():
            return
        vals, idx = vals[ok], idx[ok]
        keys = [vals["w"][:, j] for j in range(WORDS[real])] if real in WORDS else [vals]
        j = np.lexsort([idx, *keys[::-1]])[0]
        v = conv(vals[j])
        if best["value"] is None or v < best["value"]:
            best.update(value=v, index=int(idx[j]))

    _strips(n, body, inputs, params, real, helpers, start, progress,
            "real gl_b = real(0.f); u64 gl_at = ~0ull;",
            "if (gl_v == gl_v && (gl_at == ~0ull || gl_v < gl_b)) { gl_b = gl_v; gl_at = gl_i; }",
            "gl_o0[gl_t] = gl_b; gl_o1[gl_t] = gl_at;",
            [_REAL[real], ("u64", np.dtype("<u8"))], fold)
    return best


def mean(n, body, inputs=None, params=None, real="f32", helpers="", start=0, progress=True):
    """Monte Carlo: the mean of body over all i, with its standard error. Sums are kept in f64.

    Draw random numbers with Rng r(seed, i); then r.uniformf(), r.uniform(), r.normalf(), r.below(n).
    """
    tot = [0, 0.0, 0.0]

    def fold(s, s2):
        tot[1] += float(s.sum())
        tot[2] += float(s2.sum())

    _strips(n, body, inputs, params, real, helpers, start, progress,
            "double gl_s = 0, gl_s2 = 0;", "double gl_d = to_double(gl_v); gl_s += gl_d; gl_s2 += gl_d * gl_d;",
            "gl_o0[gl_t] = gl_s; gl_o1[gl_t] = gl_s2;",
            [("double", np.dtype("<f8"))] * 2, fold)
    m = n - start
    mu = tot[1] / m
    return {"mean": mu, "stderr": (max(tot[2] / m - mu * mu, 0.0) / max(m - 1, 1)) ** 0.5, "n": m}
