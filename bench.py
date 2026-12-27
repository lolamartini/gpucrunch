"""What the GPU buys, against one CPU core with numpy (or mpmath). Under a minute.

gpucrunch run --gpu -- python3 bench.py
"""
import os, time
for k in ("OMP", "OPENBLAS", "MKL"):
    os.environ[f"{k}_NUM_THREADS"] = "1"
import numpy as np
import gpucrunch as g


def rate(f, n, *a, **k):
    f(1000, *a, progress=False, **k)  # compile
    t = time.perf_counter()
    r = f(n, *a, progress=False, **k)
    return n / (time.perf_counter() - t), r


def cpu(f, n):
    t = time.perf_counter()
    f(n)
    return n / (time.perf_counter() - t)


def show(name, gpu, host):
    print(f"{name:48s} GPU {gpu:9.2e}/s   one core {host:9.2e}/s   x{gpu / host:,.0f}", flush=True)


def int_np(n, B=1 << 20):
    for s in range(0, n, B):
        i = np.arange(s, s + B, dtype=np.uint64)
        np.count_nonzero((np.bitwise_count(i * i) == 20) & (i % 7 == 3))


def mc_np(n, B=1 << 20):
    r = np.random.default_rng(1)
    for _ in range(n // B):
        a = r.random((2, B), np.float32)
        np.count_nonzero((a * a).sum(0) < 1)


def poly_np(n, B=1 << 16):
    for s in range(0, n, B):
        x = np.arange(s, s + B) * 1e-9
        for _ in range(100):
            x = x * x - 0.7
        x.min()


def poly_mp(n):
    import mpmath
    mpmath.mp.prec = 96
    c = mpmath.mpf(7) / 10
    for i in range(n):
        x = mpmath.mpf(i) / 10**9
        for _ in range(100):
            x = x * x - c


IT = "real x = ratio(i, 1000000000); real c = ratio(7, 10); for (int k = 0; k < 100; k++) x = x * x - c; return x;"
print(g.info())
show("integer filter (i*i popcount, i mod 7)", rate(g.search, 2 * 10**11, "return popcount(i * i) == 20 && i % 7 == 3;", max_hits=10)[0], cpu(int_np, 1 << 26))
show("Monte Carlo, f32", rate(g.mean, 2 * 10**11, "Rng r(1, i); float a = r.uniformf(), b = r.uniformf(); return a*a + b*b < 1.f ? 1.f : 0.f;")[0], cpu(mc_np, 1 << 26))
base = cpu(poly_np, 1 << 21)
for real, n in (("f32", 10**10), ("df64", 10**9), ("f64", 10**9)):
    show(f"100 multiply-subtracts, {real} (core: f64)", rate(g.minimize, n, IT, real=real)[0], base)
show("100 multiply-subtracts, qf128 (core: mpmath)", rate(g.minimize, 2 * 10**8, IT, real="qf128")[0], cpu(poly_mp, 3000))
