import csv
import gzip
import json
import unittest
from collections import defaultdict
from importlib.util import find_spec
from pathlib import Path

import numpy as np

if find_spec('pymoo'):
    from experiments import frontier
    from experiments.representations import FAMILIES, ORDERS, SEEDS, space, verified


@unittest.skipUnless(find_spec('pymoo'), 'requires the opt extra')
class RepresentationTests(unittest.TestCase):
    def test_equal_order_and_frequency_mapping(self):
        for n in ORDERS:
            for family in FAMILIES:
                self.assertEqual(space(n, family).order, n)
            log, linear = space(n, 'independent'), space(n, 'linear')
            x = log.sobol(3, SEEDS[0])
            np.testing.assert_array_equal(x, linear.sobol(3, SEEDS[0]))
            log_values, lin_values = log.values(x), linear.values(x)
            for name, bounds, _ in log.parameters:
                if name.endswith('.hz'):
                    self.assertTrue((lin_values[name] > log_values[name]).all())
                else:
                    np.testing.assert_array_equal(lin_values[name], log_values[name])
            self.assertFalse(np.allclose(log.decode(x).poles, linear.decode(x).poles))

    def test_frontier_includes_the_lc_pair_at_every_order(self):
        for order in frontier.ORDERS:
            for family in frontier.FAMILIES:
                model = space(order, family)
                self.assertEqual(model.order, order)
                loop = model.decode(np.full((1, model.dimension), .5))
                self.assertEqual(loop.poles.shape, (1, order))

    def test_frontier_excludes_failed_rows_and_retains_empty_seeds(self):
        base = {'order': 5, 'seed': SEEDS[0], 'status': 'ok', 'clip_positive': 'timeout', 'clip_negative': 'timeout',
                'thd_db': -115., 'imd_db': -120., 'measured_db': -5., 'gain_db': 60.}
        trade = dict(base, thd_db=-114., measured_db=-4., gain_db=62.)
        rows = [base, trade, dict(base, gain_db=58.), dict(base, measured_db=-10., status='off_target')]
        self.assertEqual(frontier.front(rows), [base, trade])
        summary = frontier.summarize(rows)
        self.assertEqual(len(summary), len(frontier.ORDERS)*len(SEEDS))
        only, = [r for r in summary if r['verified_hv']]
        self.assertEqual((only['accepted'], only['best_excess_db'], only['gain_db']), (3, -5., 62.))
        self.assertEqual(only['recovered'], 0)

    def test_frontier_reuses_the_pilot(self):
        def scores(path):
            with gzip.open(frontier.DATA / path, 'rt') as file:
                return {(r['order'], r['family'], r['seed'], r['candidate']): (r['status'], r['measured_db'], r['coordinates'])
                        for r in csv.DictReader(file) if int(r['order']) in ORDERS and r['family'] in frontier.FAMILIES}

        original = scores('representation-finalists.csv.gz')
        self.assertTrue(original)
        self.assertEqual(scores('frontier.csv.gz'), original)

    def test_verified_fronts_from_saved_shortlists(self):
        data = Path(__file__).parents[1] / 'experiments' / 'data'
        groups = defaultdict(list)
        with gzip.open(data / 'representation-finalists.csv.gz', 'rt') as file:
            for row in csv.DictReader(file):
                groups[int(row['order']), row['family'], int(row['seed'])].append(row)
        with (data / 'representations.csv').open() as file:
            runs = list(csv.DictReader(file))
        self.assertEqual(len(runs), len(ORDERS)*len(FAMILIES)*len(SEEDS))
        for run in runs:
            n, family, seed = int(run['order']), run['family'], int(run['seed'])
            rows = groups.pop((n, family, seed), [])
            self.assertEqual(len(rows), int(run['rechecked']))
            self.assertEqual(sum(r['status'] == 'ok' for r in rows), int(run['on_target']))
            self.assertAlmostEqual(verified(n, rows)['verified_hv'], float(run['verified_hv']))
        self.assertFalse(groups)

    def test_broad_outlier_replays_at_longer_windows(self):
        data = Path(__file__).parents[1] / 'experiments' / 'data'
        with gzip.open(data / 'representation-finalists.csv.gz', 'rt') as file:
            row = min((r for r in csv.DictReader(file) if r['status'] == 'ok'), key=lambda r: float(r['measured_db']))
        amp = space(int(row['order']), row['family']).amplifier(json.loads(row['coordinates']))
        bench = amp.at_idle(target_frequency_hz=500e3)
        thd = bench.distortion(1e3, .5/abs(bench.response(1e3)), cycles=16, bandwidth_hz=22e3)
        tones = (19e3, 20e3)
        imd = bench.imd(tones, .2/abs(bench.response(tones)), cycles=16, bandwidth_hz=22e3)
        self.assertAlmostEqual(thd.thd_db, float(row['thd_db']), delta=.01)
        self.assertAlmostEqual(imd.imd_db, float(row['imd_db']), delta=.01)
