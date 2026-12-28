"""A complementary pulse is a sign reversal and a time shift of the same cycle."""
from dataclasses import fields

import numpy as np

from .results import Sweep


def fold(duties):
    """Return the scan axis and each original point's position in duty space."""
    folded = np.minimum(duties, 1 - duties)
    lower = duties[duties < .5]
    upper = folded[duties > .5]
    if lower.size and upper.size:
        # E.g. 1 - .9 is not exactly .1. Snap only opposite-side pairs, never
        # collapse distinct points requested on the same side of idle.
        right = np.searchsorted(lower, upper).clip(max=lower.size - 1)
        left = (right - 1).clip(min=0)
        closest = np.where(abs(lower[left] - upper) < abs(lower[right] - upper), lower[left], lower[right])
        complementary = (1 - closest == duties[-upper.size:]) | (abs(closest - upper) <= 32 * np.finfo(float).eps * upper)
        paired = np.where(complementary, closest, upper)
        if np.all(np.diff(paired) < 0):
            folded[-upper.size:] = paired
        # Even an unrequested idle point must be checked before joining runs.
        return np.union1d(folded, [.5]), folded
    return np.unique(folded), folded


def expand_grid(samples, seed, folded):
    """Map each canonical characterization grid back into its requested interval."""
    pairs = []
    upper = seed > .5
    for row in samples:
        left = np.flatnonzero(row >= folded[0]) if seed[0] <= .5 else np.empty(0, dtype=int)
        right = np.flatnonzero((row >= folded[-1]) & (row < .5))[::-1] if upper.any() else np.empty(0, dtype=int)
        cols = np.concatenate((left, right))
        h = row[cols]
        if right.size:
            h[left.size:] = 1 - row[right]
            # Restore exact caller labels, including a rounded complementary bound.
            h[len(h) - 1 - np.searchsorted(row[right[::-1]], folded[upper])] = seed[upper]
        pairs.append((h, cols))
    width = max(len(h) for h, _ in pairs)
    duties = np.full((len(pairs), width), np.nan)
    indices = np.zeros_like(duties, dtype=int)
    for i, (h, cols) in enumerate(pairs):
        duties[i, :len(h)] = h
        indices[i, :len(h)] = cols
    return duties, indices


def expand_branches(runs, duties, folded):
    """Reflect linked runs and their return maps; a gap at idle separates two runs."""
    result = []
    for run in runs:
        i = run.loop_index
        h = duties[i]
        cols = np.searchsorted(run.duties, folded[i]).clip(max=len(run.duties) - 1)
        matches = run.duties[cols] == folded[i]
        sides = (matches,) if run.duties[-1] == .5 else (matches & (h < .5), matches & (h > .5))
        for side in sides:
            if not side.any():
                continue
            take = cols[side]
            values = {f.name: getattr(run, f.name)[take] for f in fields(Sweep)
                      if f.name not in ("loop_index", "duties")}
            values["dc_input"][h[side] > .5] *= -1
            result.append(Sweep(**values, duties=h[side], loop_index=i))
    return sorted(result, key=lambda r: (r.loop_index, r.duties[0], r.frequency_hz[0]))
