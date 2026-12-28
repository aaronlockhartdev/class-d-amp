import unittest
from unittest.mock import patch

import numpy as np
from reference_loops import AES_SECOND, NCORE, reconstructed
from scipy.signal import tf2ss

from socd import Loop, TransientStatus


def bypass_fixture(delay_factor):
    """Illustrative split of the fitted loop, not a published controller."""
    fp, qp, fl, ql, fz, qz, zero, pole, delay = NCORE

    def pair(f, q):
        return [1/f**2, 1/(f*q), 1.]

    # Cascade the three-pole inner path and a two-pole correction.
    a, b, c, _ = tf2ss([1/zero, 1.], np.convolve(pair(fl, ql), [1/pole, 1.]))
    ac, bc, cc, dc = tf2ss(pair(fz, qz), pair(fp, qp))
    w = 2 * np.pi * 1000
    A = w * np.block([[a, np.zeros((3, 2))], [bc @ c, ac]])
    B = w * np.r_[b, np.zeros((2, 1))]
    delay *= delay_factor * 1e-9
    normal = Loop.from_state_space(A, B, np.c_[dc @ c, cc], delay=delay)
    # Keep the same physical coordinates. Disconnect the correction input
    # and bypass its output so its stored state decays rather than resetting.
    A[3:, :3] = 0.
    bypass = Loop.from_state_space(A, B, np.c_[c, np.zeros((1, 2))], delay=delay)
    return normal, bypass


class RecoveryTests(unittest.TestCase):
    def test_screen_without_rediscovery(self):
        for params, expected in [(NCORE, False), (AES_SECOND, True)]:
            n, d, delay = reconstructed(params)
            loop = Loop(n, d, delay * np.array([.99, 1.01]))
            screen = loop.characterize((.1, .9), mode="screen", target_frequency_hz=500e3)
            with patch.object(Loop, "_scan", side_effect=AssertionError("unexpected search")):
                result = loop.recovery(screen.sweep, [0., [(0., 0.), (.0005, 2.), (.001, 0.)]],
                                       duration=.002)
            np.testing.assert_array_equal(result.status, TransientStatus.OK)
            np.testing.assert_array_equal(result.recovered, [[True, expected]] * 2)
            self.assertTrue((result.confirmation_s[:, 0] < .0005).all())

    def test_early_confirmation_and_limits(self):
        loop = Loop(*reconstructed(NCORE))
        target = loop.solve().branches[-1]
        r = loop.recovery(target, [0.], duration=.01, initial="target", max_events=10)
        self.assertAlmostEqual(r.confirmation_s.item() * target.refined_frequency_hz.item(), 5.)
        limited = loop.recovery(target, [0.], duration=.01, max_events=40)
        self.assertEqual(limited.status.item(), TransientStatus.EVENT_LIMIT)
        self.assertFalse(limited.recovered.item())
        late = loop.recovery(target, [[(0., 0.), (.0009, 2.), (.001, 0.)]], duration=.001001)
        self.assertEqual(late.status.item(), TransientStatus.OK)
        self.assertFalse(late.recovered.item())

    def test_nonzero_driven_target_and_validation(self):
        loop = Loop.from_state_space([[0]], [1e6], [1], -1., input_B=[-1e6])
        point, = loop.solve(input_voltage=.5).points
        result = loop.recovery(point, [.5, [(0., 1.1), (25e-6, .5)]], duration=.001)
        np.testing.assert_array_equal(result.recovered, [True, True])
        for bad in ([], [0.], [[(0., 0.), (.002, .5)]]):
            with self.assertRaises(ValueError):
                loop.recovery(point, bad, duration=.001)
        other = Loop(*reconstructed(NCORE))
        for target in (point, other.solve().branches[1], other.solve(.4).branches[-1]):
            with self.assertRaises(ValueError):
                other.recovery(target, [0.], duration=.001)

    def test_scheduled_bypass_after_overload(self):
        for factor in np.linspace(.99, 1.01, 16):
            normal, bypass = bypass_fixture(factor)
            target = normal.solve().branches[-1]
            self.assertAlmostEqual(target.frequency_hz.item() / 496146, 1., delta=.01)
            startup = normal.transient(.0005)
            self.assertEqual(startup.status, TransientStatus.OK)
            for level in (-2., 2.):
                clip = normal.transient(5e-6, input_voltage=level, initial=startup.final_state)
                self.assertEqual(clip.status, TransientStatus.OK)
                for path, hold in [(normal, 0.), (bypass, 0.), (bypass, 5e-6), (bypass, 20e-6)]:
                    steps = [(0., level), (495e-6, 0.)] if hold else level
                    run = path.transient(495e-6 + hold, input_voltage=steps, initial=clip.final_state)
                    self.assertEqual(run.status, TransientStatus.OK)
                    result = normal.recovery(target, [0.], duration=.001 - hold, initial=run.final_state)
                    self.assertEqual(result.status.item(), TransientStatus.OK)
                    self.assertEqual(result.recovered.item(), hold > 0)
                    # Check the early decision against the full observation window.
                    trace = normal.transient(.001 - hold, initial=run.final_state, input_voltage=0.)
                    self.assertEqual(trace.status, TransientStatus.OK)
                    hz = target.refined_frequency_hz.item() if hold else 25585.
                    np.testing.assert_allclose(trace.frequency_hz[-4:], hz, rtol=.002)
