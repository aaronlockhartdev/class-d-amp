import unittest
from pathlib import Path

import numpy as np

from experiments.active_rc import GBW
from experiments.challenge import physical
from experiments.mesh_check import PATTERNS as OLD
from experiments.parts import (
    ARCH,
    STEPS,
    N,
    connected,
    independent,
    mutate,
    pack,
    resize,
    tasks,
    topology,
)
from experiments.parts_check import CORNERS, PATTERNS, winners
from experiments.parts_plant import PINS, RUN, SAFE, C, R, links
from experiments.parts_probe import prune
from experiments.priorities import simulate
from experiments.study_plant import Corner, matrices


class ComponentGraph(unittest.TestCase):
    def test_starts_and_panel(self):
        jobs = list(tasks(Path('experiments/data/mesh.csv')))
        self.assertEqual(len(jobs)*N*STEPS, 15360)
        for i in range(0, len(jobs), 3):
            control, opened, fresh = jobs[i:i+3]
            np.testing.assert_equal(control[2], opened[2])
            self.assertTrue(connected(opened[2]))
            self.assertIsNone(fresh[2])
        self.assertEqual(len(CORNERS)*len(PATTERNS)*2, 208)
        self.assertTrue(set(OLD).isdisjoint(PATTERNS))

    def test_mutations_preserve_dc_and_node_bounds(self):
        rng = np.random.default_rng(293)
        signatures = set()
        for n in range(2, 6):
            u = independent(n, rng)
            self.assertTrue(connected(u))
            for _ in range(24):
                u = mutate(u, rng)
                self.assertTrue(connected(u))
                signatures.add(topology(u))
                new = resize(u.copy(), n+1 if n < 5 else n-1, rng)
                if new is not None:
                    self.assertTrue(connected(new))
            u = independent(n, rng)
            links(u)[0] = 1, 2, C, -10.
            self.assertFalse(connected(u))  # command pin lacks a DC path
        self.assertGreater(len(signatures), 70)

    def test_orphan_cut_preserves_nominal_ports(self):
        picks = winners(Path('experiments/data/parts.csv'))
        self.assertEqual(len(picks), 24)
        r, = [p for p in picks if (p['arm'], p['seed']) == ('open', '8624')]
        cut = prune(r)

        def transfer(row, safe):
            x = np.fromstring(row['coordinates'], sep=' ')
            a, b, _ = matrices(row['forms'], ARCH, x[None], Corner(4.), safe, float(row['trim']))
            s = 2j*np.pi*np.geomspace(10., 10e6, 100)
            v = np.linalg.solve(s[:, None, None]*np.eye(len(a[0]))-a[0], b[0])
            return v[:, [1, -1, -2]]

        for safe in (False, True):
            np.testing.assert_allclose(transfer(r, safe), transfer(cut, safe), atol=1e-8)

    def test_lot_and_input_scaling_in_both_modes(self):
        x = physical(independent(3, np.random.default_rng(11))[None])
        corner = Corner(4., 200e-6, lot=42)
        for safe in (False, True):
            a, b, _ = matrices('AAA', ARCH, x, corner, safe)
            aa, bb, _ = matrices('AAA', ARCH, x, corner, safe, .75)
            np.testing.assert_array_equal(a, aa)
            np.testing.assert_array_equal(b[..., 0], bb[..., 0])
            np.testing.assert_allclose(.75*b[..., 1], bb[..., 1])
        links(x)[0, 0, 0] = PINS+7
        with self.assertRaises(ValueError):
            matrices('AAA', ARCH, x, corner, False)

    def test_charge_dynamics_against_frequency_domain_kcl(self):
        # Two junctions, pin-to-pin C, switched R, feedthrough C and both input columns.
        parts = [(1, -5, RUN, 2.5), (1, 5, SAFE, 3.), (2, -2, R, 2.6),
                 (3, 5, R, 3.), (4, -2, R, 3.3), (5, -4, R, 4.), (5, 6, C, -10.),
                 (6, -2, R, 4.), (10, 6, R, 3.), (10, -4, C, -11.), (11, -5, R, 4.),
                 (11, -5, C, -10.), (11, 10, C, -11.5), (11, -2, R, 3.5)]
        x = physical(pack(1, parts, np.full(7, .5))[None])
        for safe in (False, True):
            a, b, c = matrices('A', ARCH, x, Corner(4.), safe, .93)
            self.assertEqual(c[0, -1], 0.)
            for s in 2j*np.pi*np.array([1000., 20000., 500000.]):
                v = np.linalg.solve(s*np.eye(len(a[0]))-a[0], b[0])
                m = np.diag(s*np.array([3e-12]*4+[1e-12]*(PINS-2)+[0.]))
                rhs = np.zeros((len(m), 2), complex)
                for i, j, kind, val in parts:
                    y = s*10**val if kind == C else 1/10**val
                    if kind in (SAFE, RUN):
                        y = s*1e-12+(1/(10**val+5) if safe == (kind == SAFE) else 1e-8)
                    m[i-1, i-1] += y
                    if j > 0:
                        m[j-1, j-1] += y
                        m[i-1, j-1] -= y
                        m[j-1, i-1] -= y
                    elif j == -5:
                        m[i-1, -1] -= y
                    else:
                        rhs[i-1] += y*np.array([j == -4, .93*(j == -2)])
                m[-1, 9:] = [-1., 1., s/(2*np.pi*GBW)+1e-5]
                p = np.linalg.solve(m, rhs)
                np.testing.assert_allclose(v[2], p[-1], atol=1e-10)
                np.testing.assert_allclose(v[-1], (p[0]-p[1])/(1+s*.35e-9), atol=1e-10)
                np.testing.assert_allclose(v[-2], (p[2]-p[3])/(1+s*1e-9), atol=1e-10)

    def test_replay_uses_both_wired_differences(self):
        maps = np.zeros((2, 5, 7))
        maps[:, 1, -2] = 1.
        maps[:, 3:, -1] = [.5, .25]
        policy = np.array([0., 0., .2, .04, 35.])
        v = simulate(maps, np.zeros(5), 2, .05, np.ones(1600), 0., 10., policy,
                     1.25, 20., .08, 1, -1, wired=True)
        self.assertEqual(v[0], 1)  # detector sees .5, though tap genes read zero
        self.assertEqual(v[-1], 2.)  # positive comparator difference commands -1
