import unittest
from unittest.mock import patch

import numpy as np

from experiments import evolution, islands
from experiments.parts import topology, valid_signal_paths
from experiments.parts_plant import C, R, links
from experiments.scratch import draw
from experiments.structured import Start, Workshop, graft, guided, probes


class StructuredTests(unittest.TestCase):
    def test_atomic_edits_and_full_range(self):
        rng = np.random.default_rng(100)
        x = draw(3, rng)
        before = x.copy()
        kinds, wide = set(), False
        for _ in range(250):
            result = graft(x, rng)
            if result is None:
                continue
            y, added = result
            self.assertTrue(valid_signal_paths(y))
            self.assertIn(len(added), (2, 3))
            a = links(y)[(added-5)//4]
            self.assertEqual(len(set(a[:, 0])), 1)
            kinds.add(tuple(sorted(a[:, 2])))
            wide |= ((a[:, 2] == C) & (a[:, 3] > -8)).any() and ((a[:, 2] == R) & (a[:, 3] < 1.3)).any()
        self.assertTrue(wide)
        self.assertTrue({(R, R), (R, C), (R, R, R)} <= kinds)
        np.testing.assert_array_equal(x, before)
        links(x)[:, 2] = R
        self.assertIsNone(graft(x, rng))

    def test_paired_sensitivities_and_joint_step(self):
        rng = np.random.default_rng(10)
        x, added = graft(draw(2, rng), rng)
        samples = list(probes(Start(0, x, np.zeros(5), added, (7, -12)), rng))
        self.assertEqual(len(samples), 12)
        self.assertTrue(all(valid_signal_paths(y) and topology(y) == topology(x) for y in samples))
        coords = np.flatnonzero(np.any(samples != x, axis=0))
        self.assertTrue(set(added) | {len(x)-3} <= set(coords))
        self.assertEqual(len(coords), 6)
        quality = [(7, -10), (6, 0), (7, -13), (7, -11)]+[()]*8+[(7, -12)]
        center, best, joint, half = guided(x, samples, quality)
        np.testing.assert_array_equal(best, samples[0])
        np.testing.assert_allclose(joint, samples[0]+samples[3]-center)
        np.testing.assert_allclose(half, (joint+center)/2)

    def test_progress_uses_failed_load_margin_and_preserves_ids(self):
        trial = Workshop({}, 3)
        notify = trial.observer(np.array([1, 5, 8]))
        rows = np.zeros((2, 6))
        rows[:, 3] = 1.01, 1.31
        notify(np.array([2, 0]), rows)
        hz = np.zeros((9, 3))
        hz[[1, 8], :2] = 500e3
        trial.carriers(hz)
        self.assertGreater(trial.ranks[8], trial.ranks[1])
        self.assertNotIn(5, trial.ranks)
        trial.observer(np.array([8]))(np.array([0]), rows[:1])
        trial.carriers(np.zeros((1, 3)), np.array([8]))
        self.assertEqual(trial.ranks[8][0], 2)

    def test_workshop_does_not_spend_extra_draws_or_bypass_selection(self):
        def batch(seed, f, arm, arch, step, u, policies, pool, rng, sigs, *, trace, valid, trial):
            ids = np.flatnonzero(valid)
            self.assertEqual(len(u), 64)
            trial.cost = dict.fromkeys(ids, 0.)
            m = np.tile([1., -90., -77., -95., 40., 37., .001, 1., 1.], (len(ids), 1))
            with patch.object(islands, 'refined', return_value=m[:, 1:4].copy()):
                trial.refine(f, arch, u, ids, m)
            for j, i in enumerate(ids):
                self.assertEqual(np.isfinite(m[j, 0]), i not in trial.new and i not in trial.probing)
            return {'loss': None}

        with patch.object(evolution, 'batch', side_effect=batch):
            rows = evolution.evolve((15002, 'range'), steps=16, structured=True)
        self.assertGreater(sum(r['mature'] for r in rows), 0)
        for step, row in enumerate(rows):
            self.assertIsNone(row['winner'])
            for i, token in enumerate(row['lineage'].split()):
                parent, _, op, _ = token.split(':')
                if op in ('probe', 'graft'):
                    self.assertNotIn(str(step*64+i), row['parents'].split())
                if op in ('probe', 'mature', 'best-step', 'guided'):
                    prev, slot = divmod(int(parent), 64)
                    self.assertLess(prev, step)
                    self.assertEqual(rows[prev]['island'], row['island'])
                    self.assertEqual(rows[prev]['lineage'].split()[slot].split(':')[2], 'graft')
