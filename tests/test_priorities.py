import unittest
from pathlib import Path

import numpy as np

from experiments.paired_check import picks
from experiments.priorities import (
    DEVICE,
    case,
    evaluate,
    implementation_rank,
    simulate,
)


class PriorityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = picks(Path('experiments/data/paired.csv'))['LFF-down-same']

    def test_fixed_implementation_ranking(self):
        quiet = (0, 5, 60, 3, 1)
        self.assertLess(implementation_rank(quiet), implementation_rank((1, 0, 0, 0, 0)))
        self.assertLess(implementation_rank(quiet), implementation_rank((0, 0, 10, 0, 2)))
        self.assertEqual(implementation_rank(quiet), (0, 1, 5, 60, 3))

    def test_initial_bridge_rise_waits_for_propagation(self):
        # Positive command throughout. The only edge in this 60 us trace
        # should be the pending rise at 3 us, leaving a 57 us final gap.
        v = simulate(np.zeros((2, 5, 7)), np.zeros(5), 3, 1., np.ones(60), 0., 60.,
                     np.array([1., 0., 10., 1., 0.]), *DEVICE)
        self.assertEqual(v[-2], 57.)

    def test_idle_tracks_reference_solver_and_minimum_width(self):
        trial = case(self.r, 4., 1., 1.25, 'step', 0., 80., 0., .1)
        policy = np.array([1., 0., 1., .8, 0.])
        idle = simulate(*trial, policy, *DEVICE)
        self.assertAlmostEqual(idle[8], .95345, delta=.01)
        self.assertEqual(idle[0], 0)
        self.assertEqual(idle[3], 0)
        self.assertLess(idle[-1], .005)
        stretched = simulate(*trial, policy, *DEVICE[:2], .75)
        self.assertGreater(stretched[3], 0)
        self.assertLessEqual(stretched[8], 1/1.5+.01)

    def test_internal_detection_and_projection(self):
        trial = case(self.r, 4., 1., 2.5, 'step', 1.5, 160., 0., .2)
        cases = [('step', 1.5, 4., 1., trial)]
        internal = np.array([3., 1., .2, .04, 35.])
        _, (v,), (ok,) = evaluate(cases, internal)
        self.assertTrue(ok)
        self.assertEqual(v[0], 1)
        self.assertTrue(.25 <= v[1] < .51)
        self.assertGreater(v[4], 0)
        self.assertGreater(v[5], 0)
        self.assertEqual(simulate(*trial, internal, 1e6, 1e6, 0.)[3:6].tolist(), [0., 0., 0.])
        _, _, (bare,) = evaluate(cases, np.array([1., 0., 10., 1., 0.]))
        self.assertFalse(bare)
