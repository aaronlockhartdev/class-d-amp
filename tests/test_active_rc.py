import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from experiments.active_check import winners
from experiments.active_rc import amplifier, compile_rc, components, screen, signature
from experiments.active_report import ancestry, metrics, read
from experiments.parsimony import Pick, dominates, edit, select
from experiments.refine_rc import propose, sensitive_scale

DATA = Path(__file__).resolve().parents[1]/'experiments'/'data'


class ActiveCircuitTests(unittest.TestCase):
    def test_nodal_vs_frequency_domain(self):
        forms = 'LBFRH'
        u = np.random.default_rng(902).random((4, 2+3*len(forms)))
        for load in (4., 8., np.inf):
            a, b, c = compile_rc(forms, u, load)
            self.assertEqual(a.shape[1], 11)
            matrix = []
            for hz in (1e3, 6e3, 18e3, 40e3, 100e3, 550e3):
                x = np.linalg.solve(2j*np.pi*hz*np.eye(11)-a, b)
                matrix.append((c[:, :-2] @ x+c[:, -2:])[:, 0, 0])
            np.testing.assert_allclose(np.array(matrix).T, signature(forms, u, load), rtol=1e-8)

    def test_switch_stamp_and_trim(self):
        forms = 'LBF'
        u = np.full((1, 11), .55)
        a, b, c = compile_rc(forms, u, 4.)
        switched, drive, observe = compile_rc(forms, u, 4., True)
        _, cap, parts = components(forms, u)
        delta = np.zeros_like(a)
        for k, part in zip((5, 7), parts[1:], strict=True):
            delta[:, k, k] = -.001/part[2]
        np.testing.assert_allclose(switched-a, delta)
        np.testing.assert_array_equal(b, drive)
        np.testing.assert_array_equal(c, observe)
        tone = 6e3
        trimmed = amplifier(forms, u[0], 80e-9, 4., trim=.99)
        loaded = amplifier(forms, u[0], 80e-9, 1/(.25+1e-4))
        self.assertGreater(cap.item(), 0.)
        np.testing.assert_allclose(trimmed.loop.response(tone), .99*loaded.loop.response(tone))

    def test_soft_and_hard_pruning(self):
        a = Pick(0, 'L', False, np.zeros(5), -80., np.ones(6), 550e3, .8, 40.)
        b = replace(a, step=1, forms='LF', score=-80.4)
        c = replace(b, step=2, response=np.full(6, 2.))
        self.assertTrue(dominates(a, b))
        self.assertFalse(dominates(a, c))
        for arm in 'ABCDE':
            chosen, removed = select([a, b, c], arm)
            self.assertEqual(removed, {1})
            self.assertEqual({p.step for p in chosen}, {0, 2} if arm == 'B' else {0, 1, 2})
        history = [{'step': '0', 'parent': '', 'score': '-80', 'dominated': '', 'retained': '0'},
                   {'step': '1', 'parent': '0', 'score': '-79', 'dominated': '1', 'retained': '0 1'},
                   {'step': '2', 'parent': '1', 'score': '-81', 'dominated': '', 'retained': '2 0 1'}]
        self.assertEqual(ancestry(history), ({'1'}, {'1'}, {'1'}, {'1'}))

    def test_mutations_and_refinement(self):
        rng = np.random.default_rng(89)
        p = Pick(0, 'LBFBF', True, rng.random(17), -80., np.ones(6), 550e3, .8, 40.)
        shortened = False
        for _ in range(100):
            forms, u, _ = edit(rng, p, True)
            shortened |= len(forms) < 5
            self.assertNotIn('B', forms.replace('BF', ''))
            self.assertEqual(u.shape, (32, 2+3*len(forms)))
        self.assertTrue(shortened)
        scale = sensitive_scale(p.forms, p.x, list(range(17)))
        for method in ('de', 'diffuse'):
            proposals = propose(rng, method, rng.random((16, 17)), np.arange(16), scale, .5)
            self.assertTrue(((proposals >= 0) & (proposals <= 1)).all())

    def test_frozen_panel(self):
        checks = read(DATA/'parsimony-check.csv')
        frozen = list(winners(DATA/'parsimony.csv'))
        self.assertEqual(len(frozen), 55)
        for winner, label in frozen:
            rows = [r for r in checks if r['label'] == label]
            self.assertEqual({r['step'] for r in rows}, {winner['step']})
            self.assertTrue(np.isfinite(metrics(rows)[:3]).all())
        r = frozen[0][0]
        u = np.fromstring(r['coordinates'], sep=' ')[None]
        d, _, ok, hz = screen(r['forms'], u, bool(int(r['shunt'])))
        self.assertTrue(ok.item())
        self.assertAlmostEqual(d.item()*1e9, float(r['delay'])*1e9, places=3)
        self.assertAlmostEqual(hz.item(), float(r['hz']), delta=1.)

    def test_guarded_finals(self):
        checks = read(DATA/'guard-corners.csv')
        self.assertEqual(len(checks), 18)
        for winner, label in winners(DATA/'guard-rc.csv'):
            for scale in (95, 100, 105):
                rows = [r for r in checks if r['label'] == f'{label}-{scale}']
                self.assertEqual({r['step'] for r in rows}, {winner['step']})
                self.assertTrue(metrics(rows)[-1])
                self.assertTrue(all(r['status'] == 'ok' and 400e3 <= float(r['hz']) <= 650e3 for r in rows))

    def test_return_needs_second_stage(self):
        with self.assertRaises(ValueError):
            compile_rc('LB', np.zeros((1, 8)), 4.)
