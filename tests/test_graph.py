import unittest
from pathlib import Path

import numpy as np

from experiments.challenge import CENTER, FREQ, estimates, physical
from experiments.graph import ARMS, connect, population, probes, route, starts, wires
from experiments.graph_ablate import variants
from experiments.graph_check import CORNERS, PATTERNS, paths
from experiments.paired import delays
from experiments.study_plant import Corner, matrices, model


class GraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.jobs = list(starts(Path('experiments/data/challenge.csv')))
        _, cls.f, _, u, _, cls.arch = cls.jobs[0]
        cls.n = len(cls.f)
        cls.x = physical(np.r_[u[:-5], np.zeros(cls.n*7), u[-5:]][None])[0]
        wires(cls.x, cls.n)[:, 5] = 1.

    def test_matched_backbones_and_fresh_validation(self):
        self.assertEqual(len(self.jobs), 48)
        self.assertEqual(len(CORNERS)*len(PATTERNS)*2, 208)
        populations = {}
        for seed, f, arm, u, policy, _ in self.jobs[:3]:
            rng = np.random.default_rng([seed, len(f)])
            batch, _ = population(u, policy, len(f), [], rng)
            connect(batch, [], len(f), arm, rng)
            populations[arm] = batch
        for arm in ARMS:
            for b in (slice(None, -5-7*self.n), slice(-5, None)):
                np.testing.assert_array_equal(populations[arm][:, b], populations['cascade'][:, b])
        g, j = (wires(populations[arm], self.n) for arm in ('graph', 'joint'))
        np.testing.assert_array_equal(g[:, :, :5], j[:, :, :5])
        self.assertTrue((g[:, :, 5] == 1).all())
        self.assertTrue((j[:, :, 5] < 1).any())

    def test_empty_wiring_reproduces_both_original_configurations(self):
        x = self.x
        plain = np.r_[x[:-5-7*self.n], x[-5:]]
        for safe in (False, True):
            a, b, c = matrices(self.f, self.arch, x[None], Corner(4.), safe)
            aa, bb, cc = matrices(self.f, self.arch[4:], plain[None], Corner(4.), safe)
            keep = np.r_[0:len(aa[0])-1, len(a[0])-1]
            np.testing.assert_allclose(a[:, keep][:, :, keep], aa)
            np.testing.assert_allclose(b[:, keep], bb)
            np.testing.assert_allclose(c[:, np.r_[keep, -2, -1]], cc)

    def test_injection_changes_only_external_column_and_can_restore(self):
        x = self.x.copy()
        w = wires(x, self.n)
        w[0] = self.n+4, .5, .5, 0, 0, .35, 1
        w[1] = self.n, .5, .3, self.n+2, .02, .65, 1
        r = {'forms': self.f, 'coordinates': ' '.join(map(str, x))}
        self.assertEqual([k for _, k, _ in paths(r)], ['own', 'error', 'direct'])
        for safe in (False, True):
            def circuit(name, safe=safe):
                return matrices(self.f, self.arch, route(x, self.n, name)[None], CORNERS[-2], safe)

            a, b, _ = circuit('own')
            for name in ('direct', 'error'):
                aa, bb, _ = circuit(name)
                np.testing.assert_array_equal(a, aa)
                np.testing.assert_array_equal(b[:, :, 0], bb[:, :, 0])
                if name == 'direct':
                    np.testing.assert_array_equal(bb[:, :, 1], 0)
                self.assertEqual(np.array_equal(b, bb), safe and name == 'error')
        cuts = dict(variants(x, self.n))
        self.assertEqual(set(cuts), {'minus1', 'minus2', 'plus2', 'all'})
        np.testing.assert_array_equal(wires(cuts['all'], self.n)[:, 5:], w[:, 5:])

    def test_normalization_and_disturbances_against_state_space(self):
        x = self.x.copy()
        w = wires(x, self.n)
        w[0, :3] = self.n+3, .95, .05  # bridge tap must not sense injected series noise
        w[1, 3:5] = self.n+2, .001
        abc, _, _, *_ = estimates(self.f, self.arch, x[None])
        # Isolate the transfer solve from the truncation error of the fast
        # screen: use the same idle gain as the independent probe below.
        raw = model(self.f, self.arch, x, Corner(4.), False)
        gain = raw.at_idle(target_frequency_hz=CENTER).branches[0].dc_gain
        ref, z, reject = probes(abc, gain, delays(x[None]))
        amp = model(self.f, self.arch, x, Corner(4.), False, 1.12)
        actual = amp.response(FREQ, target_frequency_hz=CENTER)
        np.testing.assert_allclose(actual, 1.12*ref[0], rtol=1e-4)
        a, b, c = abc
        for expected, index in ((z, 1), (reject, 0)):
            drive = b[0].copy()
            drive[:, 1] = 0
            drive[index, 1] = a[0, 1, 0] if index else b[0, 0, 0]
            probe = type(amp)(a[0], drive, c[:, :-2], np.zeros((2, 2)), delays(x))
            actual = probe.response(FREQ, target_frequency_hz=CENTER)
            np.testing.assert_allclose(actual, expected[0], rtol=1e-4)
