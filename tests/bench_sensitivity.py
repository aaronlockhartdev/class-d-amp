"""Time shared switching preparation and stress the production monitors near a mode boundary."""

from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np
from reference_loops import NCORE, reconstructed
from scipy.signal import tf2ss

from socd.sim import Loop, State, Status, Switching, Tone, _basis


def compare(label, loop, frequencies, amplitude, *, timing=False):
    engine = Switching(backend="cuda")
    seeds = []
    for fs, amps in zip(frequencies, amplitude, strict=True):
        tones = tuple(Tone(f, a) for f, a in zip(fs, amps, strict=True))
        seeds.append(State(loop, np.zeros(loop.poles.size), tones=tones))
    loops = [loop] * len(seeds)

    def run():
        return engine.run(loops, 0.0005, initial=seeds)

    def matrix():
        with patch.object(_basis, "_eligible", return_value=False):
            return run()

    actual, reference = run(), matrix()
    mismatched = []
    for a, b in zip(actual, reference, strict=True):
        assert a.status == b.status == Status.OK
        x, y = a.comparator_times_s, b.comparator_times_s
        mismatch = len(x) != len(y) or np.max(abs(x - y), initial=0.0) > 1e-12
        mismatched.append(mismatch)
        if timing:
            assert not mismatch and not a.matrix_retry
            np.testing.assert_allclose(a.final_state.x, b.final_state.x, rtol=1e-7, atol=1e-8)
    bad = np.asarray(mismatched)
    print(
        label,
        len(seeds),
        "timing/count disagreements:",
        bad.sum(),
        "retries:",
        sum(t.matrix_retry for t in actual),
    )
    local = np.array([t.numerically_uncertain for t in actual])
    sensitive = np.array([t.sensitive for t in actual])
    for name, mask in (("local", local), ("local + sensitivity", local | sensitive)):
        print(name, "misses:", (bad & ~mask).sum(), "extra flags:", (~bad & mask).sum())
    if timing:
        samples = [[], []]
        for rep in range(7):
            for i in (rep % 2, 1 - rep % 2):
                start = perf_counter()
                (matrix, run)[i]()
                samples[i].append(1000 * (perf_counter() - start))
        print("matrix / auto ms:", *map(median, samples))


if __name__ == "__main__":
    num, den, delay = reconstructed(NCORE)
    a, b, c, _ = tf2ss(num[::-1], den[::-1])
    nc = Loop.from_ports(a, np.column_stack((b, 0 * b)), np.vstack((c, c)), [[0, -1], [0, 0]], delay=delay)
    coupled = Loop.from_ports(
        [[-1e5, 0], [2e5, -2e5]], [[1e5, 0], [0, 1e4]], [[0, 1], [1, 0]], [[0, -1], [0, 0]], delay=1e-6
    )
    f = np.geomspace(1000, 20000, 1024)
    fs = np.column_stack((f, f + 1000))
    for name, circuit in (("coupled", coupled), ("Ncore", nc)):
        compare(name, circuit, fs, np.full_like(fs, 0.01), timing=True)

    # Deliberately oversample a basin boundary. Exact counts are platform-dependent.
    offsets = np.array([-1, 1])[:, None] * np.geomspace(1e-16, 0.001, 512)
    for name, amps in (
        ("uniform", np.linspace(0.002, 0.12, 1024)),
        ("boundary", np.unique(0.04457163483271993 + offsets)),
    ):
        compare(name, nc, np.tile([19000, 20000], (len(amps), 1)), np.column_stack((amps, amps)))
