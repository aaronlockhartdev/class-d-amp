import unittest

import numpy as np

from experiments.challenge import modal
from experiments.loaded import ARCH
from experiments.loaded_diagnosis import circuit, history
from experiments.shape_funnel import ANCHORS, paths, retime, shapes, tally
from experiments.shape_rescue import WIDTH, evaluate, flags, perturb
from experiments.study_plant import Corner
from socd.sim import Amplifier


class ShapeTests(unittest.TestCase):
    def test_paths_phase_and_delay_scan_on_historical_controls(self):
        for r in history():
            if r['arm'] != 'restored':
                continue
            (a, b, c), _, delay = circuit(r, Corner(4.))
            loop = Amplifier(a[0], b[0], c[:, :-2], c[:, -2:], delay).loop
            h = paths(a, b, c, ANCHORS)[:, :, 0, 0]
            np.testing.assert_allclose(h[0]*np.exp(-2j*np.pi*ANCHORS*delay), loop.response(ANCHORS), rtol=1e-6)
            high, peak = shapes(h)
            self.assertTrue(high[0])
            self.assertEqual(peak[0], r['seed'] == '11028')
            x = np.fromstring(r['coordinates'], sep=' ')
            with np.errstate(all='ignore'):
                modes = modal(r['forms'], ARCH, x[None], 4., False)
            self.assertEqual(retime(*modes)[0], 4)

    def test_shape_is_scale_invariant_not_an_absolute_gain_gate(self):
        h = np.array([1., 1., 3., 1., 1., 1., .001])
        high, peak = shapes(np.stack([h, 5*h, -h, 0*h, np.ones_like(h)]))
        self.assertEqual(high.tolist(), [True, True, False, False, False])
        np.testing.assert_array_equal(high, peak)

    def test_no_spare_slots_preserves_zero_counts(self):
        rows = tally('insert', 4, np.empty((0, 183)), 1)
        self.assertIn('idle', {r['stage'] for r in rows})
        self.assertFalse(any(r['count'] for r in rows))

    def test_contrast_can_have_rolloff_without_peak(self):
        h = np.array([1., 1., 1., 1., 1., 1., .001, .1, .01])
        high, peak, steep = flags(np.stack([h, 10*h, np.ones_like(h)]))
        self.assertEqual(high.tolist(), [True, True, False])
        self.assertFalse(peak.any())
        np.testing.assert_array_equal(high, steep)

    def test_rescue_preserves_structure_and_finds_known_carrier(self):
        r = next(r for r in history() if r['arm'] == 'restored' and r['seed'] == '11023')
        x = np.fromstring(r['coordinates'], sep=' ')
        batch = perturb(x, np.random.default_rng(4))
        self.assertEqual(batch.shape, (WIDTH, len(x)))
        np.testing.assert_array_equal(batch[:, -5:], np.tile(x[-5:], (WIDTH, 1)))
        for j in (2, 3, 4):
            np.testing.assert_array_equal(batch[:, j:-5:4], np.tile(x[j:-5:4], (WIDTH, 1)))
        with np.errstate(all='ignore'):
            stage, merit, high, both = evaluate(x.copy()[None])
        self.assertTrue(high[0])
        self.assertFalse(both[0])
        self.assertGreaterEqual(stage[0], 4)
        self.assertTrue(np.isfinite(merit[0]))
