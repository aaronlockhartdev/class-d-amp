import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments import evolution as ev
from experiments.evolution_check import CORNERS, LOTS, PATTERNS, prune
from experiments.parts import pack
from experiments.parts_plant import C, R, links
from experiments.priorities import DEVICE, simulate
from experiments.scratch_check import PATTERNS as PREVIOUS
from experiments.study_plant import matrices


class EvolutionTests(unittest.TestCase):
    def test_matched_initial_draws_and_budget(self):
        def capture(*args, **kwargs):
            starts.append(args[5])
            return {'loss': None}

        starts = []
        with (patch.object(ev, 'batch', side_effect=capture),
              patch('experiments.parts.ancestor', side_effect=AssertionError),
              patch('experiments.parts.tasks', side_effect=AssertionError)):
            for arm in ev.ARMS:
                ev.evolve((12001, arm), steps=1)
        self.assertEqual(len(starts), 4)
        for a in starts:
            self.assertEqual(len(a), 64)
            np.testing.assert_array_equal(a, starts[0])
        self.assertEqual(len(ev.SEEDS)*ev.DRAWS*ev.STEPS, 65536)
        self.assertTrue(set(PATTERNS).isdisjoint(PREVIOUS))
        self.assertTrue(set(LOTS[1:]).isdisjoint(c.lot for c in CORNERS))

    def test_edit_and_coordinate_bounds(self):
        rng = np.random.default_rng(34)
        ops = set()
        for n in range(2, 6):
            x, donor = ev.draw(n, rng), ev.draw(n, rng)
            before = x.copy()
            for _ in range(80):
                y, op = ev.edit(x, donor, rng)
                ops.add(op)
                self.assertTrue(ev.connected(y))
                lo, hi = ev.neighbors(x, .025, rng)
                for z in (lo, hi):
                    np.testing.assert_array_equal(links(z)[:, :3], links(x)[:, :3])
                    self.assertLessEqual(np.count_nonzero(x-z), 1)
                np.testing.assert_allclose((lo+hi)/2, x, atol=.013)
            np.testing.assert_array_equal(x, before)
        self.assertTrue({'weak', 'parallel', 'series', 'split', 'merge', 'exchange', 'scale'} <= ops)

    def test_near_miss_cannot_replace_elite_or_persist(self):
        rng = np.random.default_rng(14)
        pool = [(float(j), np.full(3, 500e3), ev.draw(3, rng), ev.BASE) for j in range(10)]
        info = {id(p): {'misses': int(j == 0), 'born': 0, 'feature': np.array([float(j)]), 'novel': j == 4}
                for j, p in enumerate(pool)}
        selected = ev.select(pool, info, 0, True)
        self.assertEqual([p[0] for p in selected[:4]], [1., 2., 0., 4.])
        self.assertEqual(len(selected), 6)
        for step, combined in ((0, False), (4, True)):
            self.assertNotIn(0., [p[0] for p in ev.select(pool, info, step, combined)])

    def test_orphan_with_loaded_input_preserves_both_ports(self):
        parts = [(1, -6, R, 3.), (2, -2, R, 3.), (3, -6, R, 3.), (4, -1, R, 3.),
                 (10, 1, R, 4.), (10, -2, C, -11.), (11, -5, R, 3.), (12, -1, R, 3.), (13, -6, R, 3.)]
        x = pack(2, parts, np.full(7, .5))
        cut = prune(x)
        self.assertEqual(cut[-1], 1)
        np.testing.assert_array_equal(cut, prune(cut))

        def ports(z, safe):
            a, b, _ = matrices('A'*int(z[-1]), ev.ARCH, z[None], CORNERS[1], safe)
            return np.linalg.solve(2j*np.pi*5e5*np.eye(len(a[0]))-a[0], b[0])[[1, -1, -2]]

        for safe in (False, True):
            np.testing.assert_allclose(ports(x, safe), ports(cut, safe), atol=1e-9)

    def test_per_channel_limits_do_not_change_replay(self):
        maps = np.zeros((2, 8, 10))
        maps[:, 4, -1] = 3.
        args = (maps, np.zeros(8), 2, .05, np.ones(1600), 0., 10., ev.BASE, *DEVICE, 2, -1)
        limits = np.zeros((2, 2))
        a = simulate(*args, wired=True, limits=limits)
        np.testing.assert_array_equal(a, simulate(*args, wired=True))
        np.testing.assert_array_equal(limits[0], 0.)
        np.testing.assert_allclose(limits[1], a[4:6])
        self.assertTrue((limits[1] > 0).all())

    def test_reporting_distinguishes_a_miss_from_negative_composite(self):
        from experiments.evolution_report import measured_loss, training

        audio = {'bridge50': -120., 'bridge84': -99.9, 'bridge_imd': -125.}
        loss, hits = measured_loss(audio, {'mohm': 3., 'reject_db': 60.})
        self.assertLess(loss, 0.)
        self.assertFalse(hits)
        row = {'arm': 'control', 'seed': '1', 'step': '0', 'loss': '', 'diversity': '0',
               'lineage': ' '.join(['99:-:wire:0']*ev.DRAWS)}
        with self.assertRaisesRegex(ValueError, 'unknown parent'):
            training([row], [1], 1)

    def test_resume_only_whole_populations(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(ev, 'STEPS', 2):
            path = Path(tmp)/'evolution.csv'
            plan = ev.remaining(path)
            with path.open('w') as file:
                writer = csv.writer(file)
                writer.writerow(['seed', 'arm', 'arch', 'step', 'draws', 'cpu_s'])
                writer.writerow([*plan[0], ev.ARCH, 0, ev.DRAWS, 1.])
                file.flush()
                with self.assertRaisesRegex(ValueError, 'partial'):
                    ev.remaining(path)
                writer.writerow([*plan[0], ev.ARCH, 1, ev.DRAWS, 1.])
                file.flush()
                self.assertEqual(ev.remaining(path), plan[1:])
                writer.writerow([*plan[0], ev.ARCH, 0, ev.DRAWS, 1.])
                file.flush()
                with self.assertRaisesRegex(ValueError, 'invalid'):
                    ev.remaining(path)
