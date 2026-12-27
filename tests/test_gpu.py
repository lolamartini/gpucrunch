"""On the GPU: arithmetic against exact rationals and mpmath, loops against numpy."""
import random
from fractions import Fraction

import pytest

cupy = pytest.importorskip("cupy")
pytest.importorskip("mpmath")
try:
    cupy.cuda.runtime.getDeviceCount()
except cupy.cuda.runtime.CUDARuntimeError:
    pytest.skip("no NVIDIA GPU", allow_module_level=True)


def _rel(got, want):
    return max(abs(g - w) / abs(w) for g, w in zip(got, want) if w)


def test_arithmetic():
    import gpucrunch as g
    rnd = random.Random(1)
    N = 20000
    val = lambda: Fraction(rnd.getrandbits(110) | 1, 1 << 109) * Fraction(2) ** rnd.randint(-12, 12) * rnd.choice((1, -1))
    for real in ("df64", "qf128"):
        x, y = g.words([val() for _ in range(N)], real), g.words([val() for _ in range(N)], real)
        X, Y = g.exact(x), g.exact(y)
        o = g.map(N, "a = x[i] + y[i]; s = x[i] - y[i]; m = x[i] * y[i]; d = x[i] / y[i]; r = sqrt(abs(x[i]));",
                  outputs=dict.fromkeys("asmdr", "real"), inputs={"x": x, "y": y}, real=real)
        O = {k: g.exact(v) for k, v in o.items()}
        size = [abs(a) + abs(b) for a, b in zip(X, Y)]
        errs = {
            "add": max(abs(p - (a + b)) / s for p, a, b, s in zip(O["a"], X, Y, size)),
            "sub": max(abs(p - (a - b)) / s for p, a, b, s in zip(O["s"], X, Y, size)),
            "mul": _rel(O["m"], [a * b for a, b in zip(X, Y)]),
            "div": _rel(O["d"], [a / b for a, b in zip(X, Y)]),
            "sqrt^2": _rel([r * r for r in O["r"]], [abs(a) for a in X]),
        }
        print("  ", real, {k: f"{float(e / Fraction(g.EPS[real])):.2f} eps" for k, e in errs.items()})
        assert all(e < 16 * Fraction(g.EPS[real]) for e in errs.values()), errs


def test_functions():
    import gpucrunch as g, mpmath as mp
    mp.mp.dps = 50
    rnd = random.Random(2)
    N = 1500
    q = lambda f: mp.mpf(f.numerator) / f.denominator
    for real in ("df64", "qf128"):
        x = g.words([Fraction(rnd.getrandbits(100), 1 << 100) * 40 - 20 for _ in range(N)], real)
        X = [q(v) for v in g.exact(x)]
        o = g.map(N, "s = sin(x[i]); c = cos(x[i]); e = exp(x[i]); l = log(abs(x[i]));",
                  outputs=dict.fromkeys("scel", "real"), inputs={"x": x}, real=real)
        O = {k: [q(v) for v in g.exact(a)] for k, a in o.items()}
        errs = {
            "sin": max(abs(p - mp.sin(a)) for p, a in zip(O["s"], X)),
            "cos": max(abs(p - mp.cos(a)) for p, a in zip(O["c"], X)),
            "exp": max(abs(p / mp.exp(a) - 1) for p, a in zip(O["e"], X)),
            "log": max(abs(p - mp.log(abs(a))) / (1 + abs(mp.log(abs(a)))) for p, a in zip(O["l"], X)),
        }
        print("  ", real, {k: f"{float(e / g.EPS[real]):.1f} eps" for k, e in errs.items()})
        assert all(e < 200 * g.EPS[real] for e in errs.values()), errs


def test_loops():
    import gpucrunch as g, numpy as np
    n = 3_000_000
    i = np.arange(n, dtype=np.uint64)
    want = i[(i * i + 1) % 1009 == 0]
    r = g.search(n, "return (i * i + 1) % 1009 == 0;")
    assert r["count"] == len(want) and r["complete"] and np.array_equal(r["hits"], want)
    r = g.search(n, "return (i * i + 1) % 1009 == 0;", max_hits=10)
    assert r["count"] == len(want) and len(r["hits"]) == 10 and not r["complete"] and set(r["hits"]) <= set(want)
    r = g.search(2**45, "return i == 12345678ull;", stop_at=1)
    assert list(r["hits"]) == [12345678] and r["searched_to"] < 2**45
    r = g.search(n, "return i % k == 0;", params={"k": 7}, start=100)
    assert r["count"] == len(range(105, n, 7)) and r["hits"][0] == 105
    y = g.map(n, "y = i * 3 + t[i % 4];", outputs={"y": "u64"}, inputs={"t": np.array([5, 6, 7, 8], np.int32)})
    assert np.array_equal(y, i * 3 + np.array([5, 6, 7, 8], np.uint64)[i % 4])
    x = (np.arange(n) - 1234567.25) ** 2
    m = g.minimize(n, "double d = (double)i - 1234567.25; return d * d;")
    assert m == {"value": float(x.min()), "index": int(x.argmin())}
    m = g.minimize(n, "return abs(real(i) * real(i) - real(2) * real(1000003) * real(1000003));", real="qf128")
    w = min(range(1414000, 1415000), key=lambda k: abs(k * k - 2 * 1000003**2))
    assert m["index"] == w and m["value"] == abs(w * w - 2 * 1000003**2)
    m = g.minimize(n, "return i < 5 ? NAN : 1.0;")
    assert m == {"value": 1.0, "index": 5}
    p = g.mean(200_000_000, "Rng r(7, i); float a = r.uniformf(), b = r.uniformf(); return a*a + b*b < 1.f ? 4.f : 0.f;")
    print("   pi by Monte Carlo:", p)
    assert abs(p["mean"] - 3.141592653589793) < 5 * p["stderr"]
    assert g.exact(g.map(1, f"y = {g.literal('0.1')} - ratio(1, 10);", real="qf128"))[0] < Fraction(1, 10**29)
    assert g.exact(g.map(2, "y = real(2305843009213693951ull) + real(i);", real="qf128")) == [2**61 - 1, 2**61]
    try:
        g.search(10, "return oops;")
    except SyntaxError as e:
        assert "oops" in str(e)
    else:
        raise AssertionError("a broken body must not compile")
