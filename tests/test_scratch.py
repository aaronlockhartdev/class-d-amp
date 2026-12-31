import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments import scratch
from experiments.parts import ARCH, connected, topology
from experiments.parts_check import PATTERNS as PILOT
from experiments.parts_plant import links
from experiments.scratch_check import CORNERS, LOTS, PATTERNS, freeze


class ScratchStudy(unittest.TestCase):
    def test_no_shared_wire_or_donor(self):
        rng = np.random.default_rng(18)
        for n in range(2, 6):
            starts = [scratch.draw(n, rng) for _ in range(128)]
            self.assertTrue(all(connected(u) for u in starts))
            self.assertEqual(len(set(map(topology, starts))), len(starts))
            wires = [{(i, j) for i, j, _ in topology(u)} for u in starts]
            self.assertFalse(set.intersection(*wires))
        with (patch('experiments.parts.tasks', side_effect=AssertionError),
              patch('experiments.parts.ancestor', side_effect=AssertionError),
              patch('experiments.parts.batch', return_value={'passed': 0}) as batch,
              patch.object(scratch, 'STEPS', 2), patch.object(scratch, 'draw', wraps=scratch.draw) as draw):
            scratch.evolve(scratch.SEEDS[0])
            self.assertEqual(batch.call_count, 2)
            self.assertEqual(draw.call_count, 2*scratch.DRAWS)

    def test_unresolved_circuit_does_not_discard_siblings(self):
        from experiments.graph import screen_metrics

        def score(f, arch, x):
            if 3 in x[:, 0]:
                raise np.linalg.LinAlgError('cannot resolve the finite transmission zeros')
            return np.repeat(x, 9, axis=1)

        x = np.arange(7)[:, None]
        with patch('experiments.graph.metrics', side_effect=score), patch('builtins.print') as rejected:
            m = screen_metrics('AAA', ARCH, x, 11016, 1)
        self.assertTrue(np.isnan(m[3]).all())
        valid = np.arange(len(x)) != 3
        np.testing.assert_array_equal(m[valid], score('AAA', ARCH, x[valid]))
        rejected.assert_called_once()

    def test_resume_only_at_complete_seed_boundary(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(scratch, 'STEPS', 2):
            path = Path(tmp)/'scratch.csv'
            with path.open('w') as f:
                writer = csv.writer(f)
                writer.writerow(['arm', 'seed', 'step', 'arch', 'draws', 'changed'])
                writer.writerow(['fresh', scratch.SEEDS[0], 0, ARCH, scratch.DRAWS, scratch.DRAWS])
                f.flush()
                with self.assertRaisesRegex(ValueError, 'partial seed'):
                    scratch.remaining(path)
                writer.writerow(['fresh', scratch.SEEDS[0], 1, ARCH, scratch.DRAWS, scratch.DRAWS])
                f.flush()
                self.assertEqual(scratch.remaining(path), scratch.SEEDS[1:])
                writer.writerow(['fresh', scratch.SEEDS[0], 1, ARCH, scratch.DRAWS, scratch.DRAWS])
            with self.assertRaisesRegex(ValueError, 'invalid scratch'):
                scratch.remaining(path)

    def test_freeze_requires_full_plan_and_keeps_missing_finalists_missing(self):
        self.assertEqual(len(scratch.SEEDS)*scratch.STEPS*scratch.DRAWS, 262144)
        self.assertEqual(len(CORNERS)*len(PATTERNS)*2, 208)
        self.assertTrue(set(PILOT).isdisjoint(PATTERNS))
        self.assertTrue(set(LOTS[1:]).isdisjoint(c.lot for c in CORNERS))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'scratch.csv'
            x = scratch.draw(3, np.random.default_rng(9))
            self.assertEqual(len(links(x)), 44)
            with path.open('w') as f:
                writer = csv.writer(f)
                writer.writerow(['arm', 'seed', 'step', 'arch', 'draws', 'channels', 'forms', 'loss', 'coordinates'])
                for seed in scratch.SEEDS:
                    for step in range(scratch.STEPS):
                        loss = {2: 9., 4: 3., 7: 8.}.get(step) if seed == scratch.SEEDS[0] else None
                        writer.writerow(['fresh', seed, step, ARCH, scratch.DRAWS, 3, 'AAA', loss,
                                         ' '.join(map(str, x)) if loss else ''])
            pick, = freeze(path)
            self.assertEqual(pick['step'], '4')
            with path.open('a') as f:
                csv.writer(f).writerow(['fresh', seed, step, ARCH, scratch.DRAWS])
            with self.assertRaisesRegex(ValueError, 'invalid search batch'):
                freeze(path)
