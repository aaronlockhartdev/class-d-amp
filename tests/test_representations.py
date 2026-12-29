import csv
import gzip
import json
import unittest
from collections import defaultdict
from importlib.util import find_spec
from pathlib import Path

import numpy as np

if find_spec('pymoo'):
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
