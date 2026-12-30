# gpucrunch

**Crunch big loops on your GPU in one line, up to 28 digits. And take turns, so the AI agents (or people) sharing
your computer don't run it into the ground.**

```python
import gpucrunch

# which of 4 billion integers pass a test?
gpucrunch.search(4 * 10**9, "return popcount(i * i) == 20 && i % 7 == 3;")

# the smallest value, and where
gpucrunch.minimize(10**9, "real x = 1 + ratio(i, 1000000000); return abs(x*x*x - x - k);", params={"k": 1}, real="df64")

# Monte Carlo, with its standard error
gpucrunch.mean(10**10, "Rng r(1, i); float a = r.uniformf(), b = r.uniformf(); return a*a + b*b < 1.f;")

# an array of results, to 28 digits
x = gpucrunch.words(["0.1", "2.5"], "qf128")
gpucrunch.map(2, "y = sin(x[i]) / sqrt(x[i]);", inputs={"x": x}, real="qf128")
```

It came out of a night when a dozen agents filled one laptop's CPU, memory, and disk while its GPU sat idle.

## Install

Linux, or Windows inside WSL 2, with Python 3.10 or later. The GPU part needs an NVIDIA card; the turn-taking
does not.

```bash
pip install "gpucrunch[cuda13]"
```

The latest from GitHub: `pip install "gpucrunch[cuda13] @ git+https://github.com/lolamartini/gpucrunch"`.

`cuda13` needs a driver that supports CUDA 13. For an older one there is `cuda12`, which has not been tested yet.
No CUDA toolkit or compiler is needed.

## GPU loops

The body is C++ (CUDA), run once for each `i` (a `u64`) from 0 to n-1. Turn `i` into your case with `/` and `%`.

| Call | Returns |
|---|---|
| `search(n, body)` | `count`, the `hits`, whether the list is `complete`, and `searched_to` |
| `minimize(n, body)` | the smallest `value` and its `index` |
| `mean(n, body)` | `mean`, `stderr`, `n` |
| `map(n, body, outputs={"y": "real"})` | numpy arrays |

- `inputs={"name": array}` gives the body lookup tables, `params={"name": 3}` scalars, and `helpers="..."` your own
  `__device__` functions.
- `real` in the body is the type you choose. `+ - * /`, comparisons, and `abs sqrt sin cos sincos exp log` work for all.
- Work is cut into launches of about 0.15 s, because Windows resets a GPU that is busy for about 2 s. One `i` must
  therefore take well under a second: bound every loop.

### Precision and speed

Consumer GPUs do 64-bit floats slowly, so `df64` and `qf128` build numbers from two and four 32-bit floats.

| `real` | Digits | GPU, items/s | One CPU core, items/s |
|---|---|---|---|
| `f32` | 7 | 4.7e10 | |
| `df64` | 14 | 3.3e9 | |
| `f64` | 16 | 7.1e8 | 1.7e7 (numpy) |
| `qf128` | 28 | 3.6e8 | 8.6e3 (mpmath) |

One item is 100 steps of `x = x*x - c`. RTX 5070 Laptop, against one core of an i7-13620H. numpy and mpmath are what
a Python user would otherwise reach for; compiled CPU code would be faster than both. `bench.py` measures your machine.

Largest errors over 20,000 random pairs against exact rationals, in units of the type's roundoff (2^-48 and 2^-96):

| | add | multiply | divide | square of sqrt |
|---|---|---|---|---|
| `df64` | 1.4 | 3.2 | 2.6 | 4.1 |
| `qf128` | 0.12 | 2.6 | 0.26 | 7.6 |

These are measurements, not proven bounds.

### Getting correct answers

- Write `ratio(1, 10)` or `gpucrunch.literal("0.1")`, not `0.1`. The literal is a double, wrong from the 17th digit.
- `df64` and `qf128` have a float's range, 1e-38 to 3e38. Keep values near 1. A `qf128` below about 1e-16 has fewer
  good digits.
- `u64` arithmetic wraps silently above 2^64.
- Try a small n against plain Python first.
- A floating-point search is evidence, not proof. Recheck what matters in exact arithmetic.

## Taking turns

```bash
gpucrunch status
gpucrunch run --cpu 1 --mem 1 -- python3 search.py
gpucrunch run --cpu 4 --mem 5 --disk -- make -j4
gpucrunch run --gpu -- python3 train.py
```

`run` waits until there is room, then starts the command at low priority, on its own cores, with thread counts set to
match. The GPU loops above queue for the GPU by themselves and let others in every 20 seconds. For your own CuPy or
PyTorch code, use `with gpucrunch.gpu():`.

- **No service to run.** A lease is a set of locked files. When a job ends or crashes, the kernel frees them.
- **Works across sandboxes.** The files can be locked through a read-only mount, so sandboxed agents and containers on
  one machine can share them.
- **Big jobs are not starved.** Requests queue, and the one at the head collects what it needs.
- **It is cooperative.** It cannot hold back a program that does not use it, though it does wait when the machine is
  already short of memory or heavily loaded.

`gpucrunch init --cpu 8 --mem 5` sets what is shared. Without it, the first use picks half the logical cores and two
thirds of the memory. The limits and locks are in `~/.local/share/gpucrunch`; set `GPUCRUNCH_HOME` to put them
elsewhere, such as a folder that every sandbox mounts.

### Telling your agents

Tools only help if agents know about them. Put something like this in your `CLAUDE.md` or `AGENTS.md`:

> Before heavy computing, run `gpucrunch status`. The same small calculation over many cases (searches, sweeps, Monte
> Carlo, high precision) goes on the GPU with `gpucrunch.search`, `minimize`, `mean`, or `map`. Run any other heavy job
> as `gpucrunch run --cpu N --mem GB -- <command>`, and ask for what it really needs.

## Related work

[GQD](https://github.com/lumianph/gpuprec) and [CAMPARY](https://hal.archives-ouvertes.fr/hal-01312858/) are
extended-precision libraries for CUDA C++ and offer more digits. gpucrunch trades digits for speed on consumer cards and
a Python interface. For ordinary array work on a GPU use [CuPy](https://cupy.dev), which gpucrunch is built on.

## Development

```bash
pip install -e ".[cuda13,test]"
pytest
```

The GPU tests are skipped where there is no NVIDIA GPU, which includes CI: run them on a real one before a release.

The arithmetic was written for [Polartrace](https://github.com/lolamartini/polartrace), after the algorithms of Dekker,
Knuth, and Hida, Li, and Bailey. License: MIT or Apache-2.0, at your choice.
