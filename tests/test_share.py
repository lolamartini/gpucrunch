"""Leases, in a shared folder of the tests' own."""
import json, os, subprocess, sys, time

import pytest

from gpucrunch import share

SHARE = [sys.executable, share.__file__]


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUCRUNCH_HOME", str(tmp_path / "folder"))
    monkeypatch.delenv("GPUCRUNCH_GPU_LEASE", raising=False)
    share.init(cpu=8, mem=5)
    return tmp_path / "folder"


def _lease(*a, cmd, **k):
    return subprocess.Popen([*SHARE, "run", *a, "--", *cmd], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **k)


def test_leases():
    a = _lease("--cpu", "2", "--mem", "2", "--gpu", cmd=["sleep", "4"])
    time.sleep(1.5)
    assert share.in_use() == {"cpu": 2, "mem": 2, "disk": 0, "gpu": 1}
    b = _lease("--gpu", "--wait", "0.5", cmd=["true"])
    assert b.wait() == 75 and "no room yet" in b.stderr.read()
    c = _lease("--cpu", "1", cmd=["true"])  # a CPU job is not held up by the GPU
    assert c.wait() == 0 and a.poll() is None
    assert a.wait() == 0 and not any(share.in_use().values())
    # killed outright: the job goes on and so does its lease, then both end
    d = _lease("--gpu", cmd=["sleep", "3"])
    time.sleep(1)
    d.kill(); d.wait()
    assert share.in_use()["gpu"] == 1
    time.sleep(3)
    assert share.in_use()["gpu"] == 0


def test_limits():
    p = _lease("--cpu", "3", cmd=[sys.executable, "-c", "import os; print(len(os.sched_getaffinity(0)), os.environ['OMP_NUM_THREADS'], os.nice(0))"])
    out = p.communicate()[0].split()
    assert int(out[0]) == 3 * max(1, os.cpu_count() // 8) and out[1:] == ["3", "19"], out
    assert _lease("--mem", "50", cmd=["true"]).wait() == 2
    assert _lease(cmd=["sh", "-c", "exit 7"]).wait() == 7
    p = _lease("--mem", "1", cmd=[sys.executable, "-c", "import time; b = bytearray(1300 << 20); time.sleep(3)"])
    assert "asked for 1" in p.communicate()[1] and p.returncode == 0


def test_contention():
    """Twelve jobs of 3 cores on 8: never more than 8 at once, and all of them finish."""
    jobs = [_lease("--cpu", "3", "--mem", "0", cmd=["sleep", "0.6"]) for _ in range(12)]
    peak = 0
    while any(j.poll() is None for j in jobs):
        peak = max(peak, share.in_use()["cpu"])
        time.sleep(0.05)
    assert all(j.returncode == 0 for j in jobs) and 6 <= peak <= 8, peak


def test_shared_folder(folder, monkeypatch, tmp_path):
    assert json.loads((folder / "config.json").read_text()) == {"cpu": 8, "mem_gb": 5, "disk": 1, "gpu": 1}
    share.init(cpu=2)  # limits already set are kept
    assert share.slots()["cpu"] == 8
    monkeypatch.setenv("GPUCRUNCH_HOME", str(tmp_path / "new"))  # made on first use
    assert share.slots()["cpu"] >= 1 and not any(share.in_use().values())


def test_read_only_folder(folder):
    """A shared folder that cannot be written, as in a sandbox, still locks."""
    for p in [folder / "locks", folder]:
        p.chmod(0o555)
    try:
        with share.gpu(wait=1):
            assert share.in_use()["gpu"] == 1
    finally:
        for p in [folder, folder / "locks"]:
            p.chmod(0o755)
