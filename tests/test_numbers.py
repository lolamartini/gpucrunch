"""Numbers in and out: no GPU needed."""
from fractions import Fraction

import numpy as np
import pytest

import gpucrunch as g


@pytest.mark.parametrize("real", ["df64", "qf128"])
def test_round_trip(real):
    for v in ("0.1", Fraction(1, 3), -7, 2**60 + 1, "1e-10"):
        got, want = g.exact(g.words([v], real))[0], Fraction(v)
        assert abs(got - want) <= abs(want) * Fraction(g.EPS[real])


def test_floats_are_kept_exactly():
    x = np.random.default_rng(1).normal(size=(50, 3))
    w = g.words(x)
    assert w.shape == x.shape and np.array_equal(g.to_f64(w), x)


def test_range_and_literals():
    with pytest.raises(OverflowError):
        g.words([1e39])
    with pytest.raises(OverflowError):
        g.words([10**39])
    text = g.literal("0.1")
    parts = [Fraction(float.fromhex(p.rstrip("f") if "p" in p else p)) for p in text[len("qf128("):-1].split(", ")]
    assert abs(sum(parts) - Fraction(1, 10)) < Fraction(1, 10**29)
