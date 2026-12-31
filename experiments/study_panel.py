"""Frozen before the 8501–8516 search. Never import this into the optimizer."""
import numpy as np

from .study_plant import Corner

# Nominal parts at the nine traditional corners plus four independent component lots.
CORNERS = tuple(Corner(r, scale=d) for r in (4., 8., np.inf) for d in (.95, 1., 1.05)) + (
    Corner(4., 100e-6, 1.05, 9721), Corner(8., 350e-6, .95, 9722),
    Corner(4., 470e-6, 1., 9723), Corner(np.inf, scale=1.05, lot=9724),
)
PATTERNS = (
    ('step', 1.06, 83., -.74, .27), ('step', -1.95, 470., .72, .93),
    ('step', -1.47, 193., 0., .39), ('step', 1.32, 296., .41, .11),
    ('burst', -1.58, 374., -.76, .88), ('two', 1.44, 309., .68, .54),
    ('clean', .84, 214., .84, .75), ('two', -.84, 232., -.84, .31),
)
GRIDS_NS = (2.5, 1.25)
# Select one zero-miss training winner per arm/seed/channel, before any held-out test.
RANK = ('loss', 'visits', 'deferred', 'exit_us', 'limiting_us')


def detector(policy, corner):
    p = policy.copy()
    if corner.lot:
        rng = np.random.default_rng([corner.lot, 905])
        p[2:4] *= rng.uniform(.98, 1.02, 2)
        p[4] *= rng.uniform(.95, 1.05)
    return p
