import unittest
from pathlib import Path

import numpy as np

from experiments.active_rc import GBW, components
from experiments.challenge import physical
from experiments.graph import wires
from experiments.graph_check import PATTERNS as PREVIOUS
from experiments.mesh import (
    ARMS,
    SLOTS,
    STEPS,
    N,
    connected,
    features,
    network,
    population,
    retain,
    tasks,
    topology,
)
from experiments.mesh_check import CORNERS, PATTERNS, winners
from experiments.mesh_report import coordinates, cuts, roots
from experiments.study_plant import Corner, matrices


class MeshTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.jobs = list(tasks(Path('experiments/data/challenge.csv')))
        cls.initial = {}
        for seed, f, arm, u, policy, _ in cls.jobs[:3]:
            cls.initial[arm] = population(u, policy, len(f), [], seed, 0, arm)[0]
        cls.plain = physical(cls.initial['cascade'][:1])[0]

    def test_starts_and_held_out_panel(self):
        self.assertEqual(len(self.jobs)*N*STEPS, 73728)
        self.assertEqual(len(CORNERS)*len(PATTERNS)*2, 208)
        self.assertFalse(set(PATTERNS) & set(PREVIOUS))
        a, b, c = (self.initial[arm] for arm in ARMS)
        np.testing.assert_array_equal(b, c)
        np.testing.assert_array_equal(a[:, np.r_[0:11, -5:0]], b[:, np.r_[0:11, -5:0]])
        self.assertTrue(all(connected(*network(x, 3)) for x in b))
        self.assertTrue(all(not features(x, 3)['modified'] for x in a))
        for name in ('split', 'paired_paths', 'multiple'):
            self.assertTrue(any(features(x, 3)[name] for x in b))

    def test_one_return_matches_previous_graph(self):
        x = self.plain.copy()
        y = np.r_[x[:11], np.zeros(21), x[-5:]]
        wires(y, 3)[:, 5] = 1.
        wires(y, 3)[1, :3] = 3, .47, .25
        network(x, 3)[1][1] = 3, -2, .47, .25
        for safe in (False, True):
            aa, bb, cc = matrices('LFF', 'net:switch', y[None], Corner(4.), safe, 1.05)
            a, b, c = matrices('LFF', 'net:mesh:switch', x[None], Corner(4.), safe, 1.05)
            keep = np.r_[0:aa.shape[1]-1, -1]
            np.testing.assert_allclose(a[:, keep][:, :, keep], aa)
            np.testing.assert_allclose(b[:, keep], bb)
            np.testing.assert_allclose(c[:, np.r_[keep[:-1], -3:0]], cc)

    def test_mixed_rc_kirchhoff_at_both_pins(self):
        x = self.plain.copy()
        _, edges = network(x, 3)
        edges[:4] = [[4, 2, .51, .7], [7, 2, .58, 0], [3, -2, .46, .36], [4, -2, .55, 0]]
        a, b, _ = matrices('LFF', 'net:mesh:same', x[None], Corner(4.), False)
        rf, rg, cf, _ = components('LFF', x[None, :11])[2][1]
        for hz in (1000., 19000., 500000.):
            s = 2j*np.pi*hz
            state = np.linalg.solve(s*np.eye(a.shape[1])-a[0], b[0])
            out, first, second, stored, third = state[[1, 2, 4, 5, 6]]
            minus = second+stored
            plus = minus+second*(s/(2*np.pi*GBW)+1e-5)
            ref = np.array([0., 1.])
            impedances = [10**(3.3+2.4*r)+(1/(s*10**(-12+4*c)) if c else 0.) for _, _, r, c in edges[:4]]
            z1, z2, z3, z4 = impedances
            np.testing.assert_allclose((first-plus)/1e4+(out-plus)/z1+(ref-plus)/z2, 0., atol=1e-12)
            current = (third-minus)/z3+(out-minus)/z4+(ref-minus)/rg
            np.testing.assert_allclose(current, stored*(1/rf+1e-8+s*(cf+2e-12)), atol=1e-12)

    def test_archived_coupled_controller_and_cascade_cut(self):
        picks = winners(Path('experiments/data/mesh.csv'))
        self.assertEqual(len(picks), 48)
        r, = [p for p in picks if (p['arm'], p['seed'], p['forms']) == ('diverse', '8625', 'LFF')]
        poles, zeros = roots(r)
        np.testing.assert_allclose(poles, [[22.70, .96]], atol=.01)
        np.testing.assert_allclose(zeros, [[63.11, 1.99]], atol=.01)
        x = coordinates(r)
        plain = dict(cuts(x, 3))['all']
        self.assertFalse(features(plain, 3)['modified'])
        np.testing.assert_array_equal(plain[-5:], x[-5:])

    def test_retention_distinguishes_connections_not_slots(self):
        x = self.plain.copy()
        y = self.initial['mesh'][1].copy()
        z = y.copy()
        network(z, 3)[1][:] = np.roll(network(y, 3)[1], SLOTS//2, axis=0)
        self.assertEqual(topology(y, 3), topology(z, 3))
        pool = [(i, np.full(3, 500e3), x, None) for i in range(8)]
        pool += [(20, np.full(3, 600e3), y, None)]
        self.assertEqual([p[0] for p in retain(pool, 3)], [0, 1, 2, 20, 3, 4])
