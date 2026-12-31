import unittest
from pathlib import Path

import numpy as np

from experiments.challenge import (
    CENTER,
    Corner,
    aim,
    burden,
    delays,
    frequencies,
    in_band,
    initial,
    matrices,
    metrics,
    modal,
    physical,
    select,
    tasks,
)
from experiments.challenge_check import OFF, electrical, fitted
from experiments.priorities import simulate


class ChallengeTests(unittest.TestCase):
    def test_target_retains_a_fast_parent_without_displacing_the_in_band_reserve(self):
        pool = [(i, np.full(3, hz)) for i, hz in enumerate([900e3, 750e3, 700e3, 600e3, 590e3, 570e3])]
        pool.extend((20+i, np.full(3, 505e3)) for i in range(6))
        hard, target = select(pool, 'hard'), select(pool, 'target')
        self.assertEqual(sum(in_band(p[1]) for p in hard), 6)
        self.assertEqual(sum(in_band(p[1]) for p in target), 3)
        self.assertFalse(in_band(np.array([500e3, 500e3, 550001.])))

    def test_aim_cap_and_independent_electrical_probe(self):
        donors = next(tasks(Path('experiments/data/paired.csv')))[3]
        u = initial('LFF', donors, np.random.default_rng(99), 32)
        p, c, _ = modal('LFF', 'same', physical(u), 4., False)
        aim(p, c, np.full(len(u), CENTER), u[:, -3])
        x = physical(u)
        self.assertLess(burden(x).max(), .02)
        hz = frequencies('LFF', 'same', x, False)
        i = np.flatnonzero(in_band(hz) & (abs(hz[:, 0]-CENTER) < 1.))[0]
        y = x[i:i+1]
        a, b, obs = matrices('LFF', 'same', y, Corner(4.), False)
        actual = electrical(a[0], b[0, :, 0], obs, delays(y[0]))
        np.testing.assert_allclose(metrics('LFF', 'same', y)[0, -2:],
                                   [actual['mohm'], actual['reject_db']], rtol=1e-4)

    def test_dead_time_diode_polarity(self):
        # A positive starting current opposes the pending rise. A negative
        # current commutates the switch node before turn-on, avoiding hard loss.
        maps = np.zeros((2, 5, 7))
        maps[:, 0, 0] = 1
        for current, hard in ((1., 1), (-1., 0)):
            loss = np.zeros(4)
            simulate(maps, np.array([current, 0., 0., 0., 0.]), 3, .005, np.ones(200),
                     0., 0., OFF, 1., 10., .08, dead_us=.02, loss=loss)
            np.testing.assert_allclose(loss, [1, hard, hard, .02])

    def test_assumed_lc_preserves_fitted_idle(self):
        _, _, info = fitted(2.5)
        self.assertAlmostEqual(info['idle'], 496146., delta=1.)
