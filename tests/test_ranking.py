import unittest
from importlib.util import find_spec

import numpy as np

if find_spec('pymoo'):
    from experiments.ranking import compare, metrics, select


@unittest.skipUnless(find_spec('pymoo'), 'requires the opt extra')
class RankingTests(unittest.TestCase):
    def test_extremes_and_nearest_dominated_matches(self):
        f = np.array([[.1, .8], [.8, .1], [.3, .3], [.32, .32], [.1, .85], [.82, .11], [.9, .9]])
        selected, front = select(f, 6)
        np.testing.assert_array_equal(selected, [2, 0, 1, 3, 4, 5])
        np.testing.assert_array_equal(front, [1, 1, 1, 0, 0, 0])
        # A front smaller than half the sample still produces distinct matches.
        np.testing.assert_array_equal(select(np.arange(20).reshape(10, 2), 8)[0], np.arange(8))

    def test_reversal_and_rejections(self):
        rows = [{'order': 6, 'method': 'sobol', 'seed': 229, 'feasible': 1, 'status': 'ok', 'front': int(i == 0),
                 'screen_db': i, 'adaptive_db': i, 'gain_db': 40, 'measured_db': 3-i} for i in range(6)]
        rows[4]['status'] = 'off_target'
        rows[5]['feasible'] = 0
        result = metrics(rows)
        self.assertEqual(result['paired'], 4)
        self.assertEqual(result['rho'], -1)
        self.assertEqual(result['tau'], -1)
        self.assertEqual(result['recall'], 0)
        self.assertEqual(result['common'], 0)
        self.assertEqual(result['regret_1'], 3)
        self.assertEqual(result['regret_4'], 0)
        self.assertEqual(result['spread_regret_4'], 3)
        self.assertAlmostEqual(result['hv_retained_4'], 47/50)

    def test_policy_picks_do_not_change_the_matched_sample(self):
        rows = [{'order': 3, 'seed': 229, 'method': 'nsga2', 'feasible': i != 3, 'status': 'ok',
                 'front': 1, 'sample': i < 2, 'top': i in (0, 3), 'spread': i in (1, 2),
                 'screen_db': i, 'adaptive_db': i, 'gain_db': 35+i, 'measured_db': 10-i} for i in range(4)]
        result = compare(rows)
        self.assertEqual(result['paired'], 2)
        self.assertEqual(result['best_db'], 9)
        self.assertEqual(result['top_checked'], 2)
        self.assertEqual(result['top_passed'], 1)
        self.assertEqual(result['top_db'], 10)
        self.assertEqual(result['spread_db'], 8)
