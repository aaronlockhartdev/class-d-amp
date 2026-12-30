import unittest
from collections import Counter

import numpy as np

from experiments.behavior import FREQUENCIES, distances
from experiments.circuits import plant, sample
from experiments.conditioning import multi_delay
from experiments.directed_growth import measure
from experiments.generation import GRAPHS, modes, propose, residual, screen
from experiments.growth import active


class GenerationTests(unittest.TestCase):
    def test_space(self):
        self.assertEqual(len(set(GRAPHS)), 528)
        self.assertEqual(Counter((len(r), len(c)) for r, c in GRAPHS),
                         {(2, 1): 2, (2, 2): 1, (3, 1): 15, (3, 2): 43, (4, 1): 56, (4, 2): 411})

    def test_loaded_response(self):
        # Independent nodal solve without eliminating capacitor constraints.
        rng = np.random.default_rng(33)
        s = 2j*np.pi*500e3
        for graph in GRAPHS:
            r, c = graph
            values = sample(graph, rng.random((1, len(r)+len(c))), True)
            a, b, obs = (x[0] for x in plant(graph, values, 4.))
            actual = obs @ np.linalg.solve(s*np.eye(len(a))-a, b)
            nodes = np.delete(np.eye(1+max(max(e) for e in r+c)), 2, axis=1)
            y = 1/(.03+s*30e-6)
            matrix = (y+.25+s*680e-9)*np.outer(nodes[1], nodes[1])
            for (i, j), g in zip(r+c, np.r_[1/values[0][0], s*values[1][0]], strict=True):
                d = nodes[i]-nodes[j]
                matrix += g*np.outer(d, d)
            expected = np.linalg.solve(matrix, y*nodes[1])
            np.testing.assert_allclose(actual, expected[:2], rtol=1e-8)

    def test_feedback_capacitor(self):
        base = plant(GRAPHS[0], (np.array([[5e3, 2e3]]), np.array([[100e-12]])), 4.)
        s = 2j*np.pi*500e3
        for switch in (-1, 0):
            a, b, obs = (x[0] for x in active(base, (('F', 0),), np.full((1, 1, 3), .5), switch))
            x = np.linalg.solve(s*np.eye(len(a))-a, b)
            gain = obs[0] @ x / (base[2][0, 0] @ x[:base[1].size])
            yf = .0001 + s*100e-12 + (.001 if switch == 0 else 0)
            expected = 1/(s/(2*np.pi*20e6)+1e-5+yf/(yf+.0001))
            np.testing.assert_allclose(gain, expected)

    def test_delay_and_competing_mode(self):
        # Graph 517 has an extra high-Q idle mode on open circuit. A failed
        # numerical refinement there cannot be evidence for a unique carrier.
        graph = GRAPHS[517]
        u = np.random.default_rng([2718, 517]).random((52, 7))
        values = sample(graph, u[51:, :-1], True)
        p, c, _ = modes(plant(graph, values, 4.))
        delay = propose(p[0], c[0], 3, 0.)
        self.assertAlmostEqual(delay*1e9, 127.65369, places=4)
        self.assertLess(abs(residual(p[0], c[0], .5, 500e3, delay)), 1e-11)
        result = screen(*modes(plant(graph, values, np.inf)), np.array([delay]))[0]
        self.assertTrue(result[2] or result[5])

    def test_joint_delay(self):
        graph = GRAPHS[0]
        values = sample(graph, np.random.default_rng(7).random((32, 3)), True)

        def build(load, keep):
            return plant(graph, tuple(x[keep] for x in values), load)

        delays = multi_delay(build, .05)
        self.assertTrue(np.isfinite(delays).any())
        for load in (4., 8., np.inf):
            p, c, _ = modes(build(load, slice(None)))
            for j in np.flatnonzero(np.isfinite(delays)):
                for t in delays[j]*np.array([.95, 1., 1.05]):
                    self.assertTrue(50e-9 <= t <= 150e-9)
                    a, b = (residual(p[j], c[j], .5, hz, t) for hz in (400e3, 650e3))
                    self.assertLessEqual(a*b, 0.)

    def test_behavior_coordinates(self):
        a = {f'{key}{i}': 0. for key in ('db', 'deg') for i in range(len(FREQUENCIES))}
        a.update(hz_4=500e3, hz_8=490e3, hz_inf=450e3, radius=.8, delay_s=1e-7, dc_db=-10.)
        b = dict(a, hz_inf=470e3, deg0=1.5, dc_db=-13.)
        scores = distances([a, b])
        self.assertEqual([scores[k].item() for k in ('shape', 'operation', 'joint', 'physical')],
                         [.5, 2., 2., 3.])

    def test_switching_replay(self):
        # Rounded one-channel fixture from the independent growth study.
        u = np.array([.871, .378, .397, .018, .629, .109, .237, .122])
        result = measure((2, (('G', 0),)), u, 69.93e-9, 0, validate=True)
        self.assertEqual(result['status'], 'ok')
        self.assertEqual((result['rails'], result['recovered'], result['bare_recovered']), (6, 6, 6))
        self.assertLess(result['thd'], -60.)
