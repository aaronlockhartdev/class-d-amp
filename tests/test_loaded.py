import json
import unittest
from unittest.mock import patch

import numpy as np

from experiments import evolution, loaded
from experiments.evolution_check import prune
from experiments.graph import performance, probes
from experiments.parts import pack, valid_signal_paths
from experiments.parts_plant import RUN, SAFE, C, R, compile_net, links
from experiments.priorities import DEVICE, simulate
from experiments.study_plant import Corner, matrices


class LoadedTests(unittest.TestCase):
    def test_contact_load_matches_independent_voltage_divider(self):
        # Two series resistors load the terminal via a 100 mΩ trace. Include
        # junction/pad parasitics and verify the actual load, not just tap gain.
        x = pack(0, [(5, -1, R, 1.), (5, 0, R, 2.), (5, 0, C, -7.)], np.full(7, .5))
        for safe in (False, True):
            a, b, _ = matrices('', loaded.ARCH, x[None], Corner(4.), safe)
            for freq in (0., 1000., 20000., 500000.):
                s = 2j*np.pi*freq
                w = 2*np.pi*36000
                z5 = 1/(.01+s*(1e-7+1e-12))
                contact = 1/(s*100e-12+1/(10+z5))
                y = .2501+s/(5*w)+1/(.1+contact)
                expected = 1/(1+(.03+s*5/w)*y)
                v = np.linalg.solve(s*np.eye(len(a[0]))-a[0], b[0, :, 0])
                np.testing.assert_allclose(v[1], expected, rtol=1e-8)
        other = x.copy()
        other[-5:-3] = 0.
        np.testing.assert_array_equal(matrices('', loaded.ARCH, other[None], Corner(4.), True)[0], a)

    def test_loaded_branch_survives_pruning_and_burden_probe(self):
        parts = [(1, -1, R, 4.), (2, -2, R, 4.), (3, -2, R, 4.), (4, 0, R, 4.),
                 (5, -1, R, 1.), (5, 0, R, 2.)]
        x = pack(0, parts, np.full(7, .5))
        np.testing.assert_array_equal(x, prune(x, loaded=True))
        losses = {}
        abc = compile_net(0, x[None], Corner(4.), False, loaded=True, losses=losses)
        probes(abc, np.array([[1.]]), np.array([100e-9]), losses=losses)
        self.assertAlmostEqual(losses['fraction'][0], 4/110.1, places=6)

    def test_optional_sensor_load_and_bandwidth(self):
        x = pack(0, [(1, -3, R, 3.)], np.full(7, .5))
        a, _, _ = matrices('', loaded.ARCH, x[None], Corner(4.), False)
        self.assertAlmostEqual(a[0, 0, 0]/a[0, 0, 1], .04)
        self.assertAlmostEqual(a[0, -3, 0], 2*np.pi*10e6)
        links(x)[0, 1] = -1
        a, _, _ = matrices('', loaded.ARCH, x[None], Corner(4.), False)
        self.assertAlmostEqual(a[0, 0, 0]/a[0, 0, 1], .03)

    def test_strict_paths_in_both_modes(self):
        parts = [(1, -4, RUN, 3.), (1, -1, SAFE, 3.), (2, -2, R, 3.), (3, -2, R, 3.), (4, 0, R, 3.),
                 (10, -2, R, 4.), (11, -5, R, 4.), (12, 0, R, 4.), (13, -6, R, 4.)]
        x = pack(2, parts, np.full(7, .5))
        self.assertTrue(valid_signal_paths(x))
        for row, col, value in [(1, 1, 0.), (2, 1, 0.), (2, 1, .5), (3, 3, np.inf), (4, 3, -8.), (0, 2, 9.)]:
            y = x.copy()
            links(y)[row, col] = value
            self.assertFalse(valid_signal_paths(y))

    def test_thd_remains_directional_and_band_is_flat(self):
        base = np.array([-10., -10., -10., 0., 1.])
        for j in range(5):
            better = base.copy()
            better[j] -= 1.
            self.assertLess(performance(better), performance(base))
        self.assertEqual(loaded.band_error(np.array([450e3, 500e3, 550e3])), 0.)
        self.assertGreater(loaded.band_error(np.array([449e3, 500e3, 551e3])), 0.)

    def test_settling_includes_tracking_without_a_detector_visit(self):
        maps = np.zeros((2, 8, 10))
        args = (maps, np.zeros(8), 2, .05, np.r_[np.ones(400), np.zeros(1200)], 0., 10.,
                evolution.BASE, *DEVICE, 2, -1)
        self.assertEqual(simulate(*args, wired=True)[2], 0.)
        self.assertAlmostEqual(simulate(*args, wired=True, settling=True)[2], 10.)

    def test_matched_starts_and_locality(self):
        starts = []

        def capture(*args, **kwargs):
            starts.append((args[5], kwargs['valid']))
            return {'loss': None}

        with patch.object(evolution, 'batch', side_effect=capture):
            for arm in loaded.ARMS:
                evolution.evolve((15000, arm), steps=1)
        for a, b in zip(*starts, strict=True):
            np.testing.assert_array_equal(a, b)
        x = starts[0][0][starts[0][1]][0]
        rng = np.random.default_rng(3)
        for _ in range(10):
            for y in loaded.adjust(x, .04, rng):
                self.assertTrue(valid_signal_paths(y))
                np.testing.assert_array_equal(links(y)[:, :3], links(x)[:, :3])
                self.assertLessEqual(np.linalg.norm(y-x), .04000001)

    def test_frontier_keeps_audio_recovery_tradeoffs(self):
        base = {'thd50': -111, 'thd84': -101, 'imd': -116, 'mohm': 2, 'reject_db': 62, 'settling_us': 50}
        points = [base, {**base, 'settling_us': 60}, {**base, 'thd50': -110, 'settling_us': 40}]
        front = loaded.frontier([{'seed': 1, 'arm': 'range', 'step': 0, 'eligible': json.dumps(points)}])
        self.assertEqual([p['settling_us'] for p in front], [50, 40])
