# socd

Simulate self-oscillating Class-D amplifiers with a linear circuit, a two-level bridge and transport delay. Find periodic operating points, simulate startup and transients, and compare predicted bridge distortion with measurements from switching events.

## Run a simulation

From the checkout, use Python 3.13 and [uv](https://docs.astral.sh/uv/):

```sh
uv sync --locked
uv run python
```

```python
from socd.sim import Analytic, Loop, Status, Switching

loop = Loop.from_zpk([], [-1e5], 1e5, delay=1e-6)
idle, = Analytic().solve(loop)
trace = Switching().run(loop, 100e-6)
assert trace.status is Status.OK
print(idle.frequency_hz, trace.frequency_hz[-1])  # both about 261.9 kHz
```

The model does not include device losses, dead time or saturation. An attracting periodic solution need not be the one reached from rest.

## Documentation

Start with the [worked example](docs/index.md), [measurement guide](docs/guides/distortion.md) or [architecture notes](docs/architecture/index.md). The API reference is generated from the package with [Zensical](https://zensical.org/docs/setup/extensions/mkdocstrings/) and [mkdocstrings](https://mkdocstrings.github.io/python/usage/).

```sh
uv run --group docs zensical serve
uv run --group docs zensical build --clean --strict
```

The static site is written to `build/docs/`. Documentation dependencies are not part of the runtime package.

## Verify

```sh
uv run python -W error -m unittest discover -s tests
# On Linux x86-64 with a compatible NVIDIA driver:
SOCD_TEST_CUDA=1 uv run --extra cuda python -W error -m unittest discover -s tests
```

Without `SOCD_TEST_CUDA=1` the CUDA parity tests are **skipped**. CI has no GPU, so run the second command before merging any change to `_events.py`, `_basis.py`, `_cuda.py` or a `.cu` file: the CPU and CUDA engines are separate implementations of the same algorithm.

Numba caches compiled code per source file and does not notice a change in a function inlined from another file. After editing `_events.py`, `_modal.py` or `_periodic.py`, delete the stale cache before testing or timing:

```sh
find src tests -name '*.nb[ic]' -delete
```

Style: `uv run ruff check` and `uv run ruff format --check`.

See [batching and execution](docs/guides/batches.md) for device selection, calibration and reproducible timing.
