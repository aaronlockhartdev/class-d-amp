"""Benchmark complete batches, including host work, numerical retries and device contention."""

from statistics import median
from time import perf_counter
from typing import Literal, NamedTuple

import numpy as np


def _split(sizes, rates):
    # Largest remainder rounding preserves each group exactly, even for tiny batches.
    plan = []
    for size, row in zip(sizes, rates, strict=True):
        ideal = size * row / row.sum()
        counts = ideal.astype(int)
        for i in np.argsort(counts - ideal)[: size - counts.sum()]:
            counts[i] += 1
        plan.append(tuple(counts.tolist()))
    return tuple(plan)


class Plan(NamedTuple):
    """Measured allocation: one count per device in each shape group, plus dispatch policy."""

    counts: tuple[tuple[int, ...], ...]
    policy: Literal["static", "sequential", "steal"] = "static"


def benchmark(groups, families, devices, execute, work, repeats, independent):
    """Time whole plans, not the sum of isolated solver timings."""
    sizes = tuple(len(ids) for _, ids in groups)
    scores = {}

    def trial(counts, policy="static"):
        plan = Plan(counts, policy)
        if plan in scores:
            return
        execute(plan)  # Warm JIT compilation, CUDA contexts and allocation pools.
        samples = []
        for _ in range(repeats):
            start = perf_counter()
            execute(plan)
            samples.append(perf_counter() - start)
        scores[plan] = median(samples)

    costs = []
    for i in range(len(devices)):
        plan = tuple(tuple(n if j == i else 0 for j in range(len(devices))) for n in sizes)
        trial(plan)
        costs.append(scores[Plan(plan)])
    if len(devices) == 1:
        return scores

    rates = np.broadcast_to(1 / np.array(costs), (len(sizes), len(devices))).copy()
    if len(sizes) > 1:
        # Time each shape in isolation as well. Some loops require dense retries.
        for k in range(len(sizes)):
            for i in range(len(devices)):
                samples = []
                for _ in range(repeats):
                    start = perf_counter()
                    work(i, *groups[k])
                    samples.append(perf_counter() - start)
                rates[k, i] = sizes[k] / median(samples)
        queued = np.zeros(len(devices))
        whole = np.zeros_like(rates)
        costs = np.asarray(sizes)[:, None] / rates
        for k in np.argsort(-costs.min(axis=1)):
            i = np.argmin(queued + costs[k])
            queued[i] += costs[k, i]
            whole[k, i] = 1
        trial(_split(sizes, whole))

    if len(set(families)) == 2 and len(devices) == 2:
        # Test both solver placements even when isolated rates favor the same device.
        for family in dict.fromkeys(families):
            trial(tuple((n, 0) if f == family else (0, n) for f, n in zip(families, sizes, strict=True)))

    split = _split(sizes, rates)
    trial(split)
    if independent:
        trial(independent)
        trial(independent, "sequential")
        trial(split, "steal")
    if "cpu" in devices:
        # GPU launches have a large fixed cost. A rate-proportional CPU share
        # can be too large; measure smaller shares under real contention.
        i = devices.index("cpu")
        for fraction in (0.5, 0.25, 0.0):
            adjusted = rates.copy()
            adjusted[:, i] *= fraction
            trial(_split(sizes, adjusted))
    return scores
