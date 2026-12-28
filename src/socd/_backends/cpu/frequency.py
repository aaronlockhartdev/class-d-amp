"""Audio-band gain and continuous-time margin estimates."""
import numpy as np

from ..._rational import evaluate, roots
from .scan import _landmarks


def frequency_metrics(circuits, frequencies, gains, counts, audio, audio_points=256):
    crossover, margin = np.full((2, *frequencies.shape), np.nan)
    audio_gain, audio_frequency = np.full((2, len(counts)), np.nan)
    audio_grid = np.geomspace(*audio, audio_points)
    for i, (num, den, delay) in enumerate(zip(*circuits[:3])):
        m = counts[i]
        f, gain = frequencies[i, :m], gains[i, :m]
        if not m or not (np.isfinite(gain) & (gain > 0)).all():
            continue
        features = _landmarks(num, den, 0., max(audio[1], f.max() / 2))
        if audio[1] < f.min() / 2:
            grid = np.union1d(audio_grid, features[(features >= audio[0]) & (features <= audio[1])])
            s = 2j * np.pi * grid
            with np.errstate(divide="ignore", invalid="ignore"):
                magnitude = abs(evaluate(s, num) / evaluate(s, den))
            if np.isfinite(magnitude).all() and magnitude.min() > 0:
                audio_frequency[i] = grid[magnitude.argmin()]
                audio_gain[i] = 20 * np.log10(magnitude.min() * gain.min())
        if np.all(roots(den).real < 0) and (evaluate(0., num) / evaluate(0., den)).real > 0:
            # Reject impossible crossovers in bulk before constructing per-duty grids.
            limit = f / 2
            s = 2j * np.pi * limit
            with np.errstate(divide="ignore", invalid="ignore"):
                at_limit = abs(gain * evaluate(s, num) / evaluate(s, den))
            for j in np.flatnonzero(at_limit <= 1 + 1e-12):
                crossover[i, j], margin[i, j] = _estimated_margin(num, den, delay, gain[j], limit[j], features)
    return audio_gain, audio_frequency, crossover, margin


def _estimated_margin(num, den, delay, gain, limit, features=None):
    def response(f):
        s = 2j * np.pi * f
        return gain * evaluate(s, num) / evaluate(s, den) * np.exp(-delay * s)

    f = np.r_[0., np.geomspace(limit * 1e-8, limit, 512)]
    if features is not None:
        f = np.union1d(f, features[features < limit])
    loop = response(f)
    above = np.abs(loop) >= 1
    crossings = np.flatnonzero(above[:-1] != above[1:])
    if not np.isfinite(loop).all() or np.abs(loop[0]) <= 1 or crossings.size != 1 or above[-1]:
        return np.nan, np.nan
    j = crossings[0]
    lo, hi = f[j:j + 2]
    for _ in range(40):
        mid = (lo + hi) / 2
        if abs(response(mid)) >= 1:
            lo = mid
        else:
            hi = mid
    # Unwrap the rational path separately; the transport-delay phase is known exactly.
    rational = loop[:j + 1] * np.exp(2j * np.pi * delay * f[:j + 1])
    at_crossing = response(mid) * np.exp(2j * np.pi * delay * mid)
    angle = np.unwrap(np.angle(np.r_[rational, at_crossing]))[-1] - 2 * np.pi * delay * mid
    return mid, np.pi + angle
