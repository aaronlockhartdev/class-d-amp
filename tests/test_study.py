import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.study import (
    ARMS,
    BASE,
    BATCHES,
    TRAIN,
    architecture,
    batch_screen,
    initial,
    tasks,
)
from experiments.study_check import freeze
from experiments.study_panel import CORNERS, GRIDS_NS, PATTERNS
from experiments.study_plant import Corner, matrices, system, trials


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.jobs = list(tasks(Path('experiments/data/paired.csv')))
        cls.x = cls.jobs[0][-1]['LFF']

    def test_budget_and_matched_starts(self):
        self.assertEqual(len(self.jobs)*sum(BATCHES), 250080)
        self.assertEqual(len(CORNERS)*len(PATTERNS)*len(GRIDS_NS), 208)
        for arm in ARMS:
            self.assertEqual(sum(job[0] == arm for job in self.jobs), 80)
        for group in zip(*[iter(self.jobs)]*3, strict=True):
            starts = [initial(f, d, np.random.default_rng([seed, len(f)]), BATCHES[0])
                      for _, seed, f, d in group]
            np.testing.assert_equal(starts[0], starts[1])
            np.testing.assert_equal(starts[0], starts[2])
        self.assertEqual({architecture('retained', s, 8501) for s in range(16)}, {'switch', 'nested'})

    def test_freeze_requires_complete_search_and_zero_misses(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'study.csv'
            with path.open('w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(('arm', 'seed', 'channels', 'step', 'draws', 'misses', 'loss',
                                 'visits', 'deferred', 'exit_us', 'limiting_us'))
                for arm, seed, forms, _ in self.jobs:
                    for step, size in enumerate(BATCHES):
                        writer.writerow((arm, seed, len(forms), step, size, int(step == 0), step, 0, 0, 0, 0))
            winners = freeze(path)
            self.assertEqual(len(winners), len(self.jobs))
            self.assertTrue(all(r['step'] == '1' for r in winners))
            with path.open('a', newline='') as file:
                csv.writer(file).writerow((arm, seed, len(forms), step, size, 0, 0, 0, 0, 0, 0))
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                freeze(path)
            path.write_text('arm,seed,channels,step,draws\n')
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                freeze(path)

    def test_coupled_states_and_load_kcl(self):
        corner = Corner(4., 200e-6)
        for arch in ('nested', 'same', 'switch', 'independent'):
            a, b, c = matrices('LFF', arch, self.x[None], corner, False)
            safe, _, obs = matrices('LFF', arch, self.x[None], corner, True)
            self.assertEqual(a.shape, safe.shape)
            np.testing.assert_equal(c, obs)
            np.testing.assert_equal(a[:, :2], safe[:, :2])
            self.assertEqual(a[0, -2, -2], -4/200e-6)
            self.assertEqual(a[0, 1, 0], -a[0, 1, -2])
            self.assertAlmostEqual(a[0, -1, -1], -(1/335+1e-8)/4e-12)
            self.assertEqual(b[0, -1, 0], 0.)
            self.assertEqual(a[0, -1, 2] == safe[0, -1, 2], arch in ('same', 'independent'))
            self.assertFalse(np.array_equal(a, safe))

    def test_component_lot_and_fixed_nominal(self):
        u = np.tile(self.x, (2, 1))
        u[1, -2:] = [.1, .9]
        c = Corner(4., lot=97)
        a, _, _ = matrices('LFF', 'same', u, c, False)
        np.testing.assert_equal(a[0], a[1])
        np.testing.assert_equal(a, matrices('LFF', 'same', u, c, False)[0])
        self.assertFalse(np.array_equal(a, matrices('LFF', 'same', u, Corner(4.), False)[0]))
        safe, _, _ = matrices('LFF', 'same', u, c, True)
        self.assertFalse(np.array_equal(safe[0], safe[1]))
        np.testing.assert_equal(a[:, :2], safe[:, :2])

    def test_training_with_reactive_load(self):
        for recovery in (False, True):
            self.assertTrue(batch_screen('LFF', 'same', self.x[None], recovery)[0])
        corner, patterns = TRAIN[-1]
        plant = system('LFF', 'same', self.x, corner, .99984, 5.)
        score, values, ok = trials(plant, corner, patterns, BASE, 3)
        self.assertTrue(ok.all())
        self.assertEqual(score[0], 0)
        self.assertGreater(values[0, 0], 0)
        self.assertEqual(values[1, 0], 0)
