import unittest
from dataclasses import replace

import numpy as np
from reference_loops import AES_FIRST, AES_SECOND, NCORE, branch, fixture_loop, reconstructed
from scipy.integrate import quad_vec

from socd.analysis import (
    Branch,
    DistortionModel,
    ModeStatus,
    measure_imd,
    measure_spectrum,
    measure_thd,
    thd_sweep,
)
from socd.sim import Analytic, Loop, State, Status, Switching, Tone


class SpectralTests(unittest.TestCase):
    def test_noncoherent_physical_window_including_steps_and_both_feedthroughs(self):
        # Rail the bridge so the exact time-domain response is independent of event search.
        a, w, phase, step = 5000.0, 2 * np.pi * 1234.0, 0.7, 0.00032
        loop = Loop.from_ports([[-a]], [[a, a]], [[0], [1]], [[0, -1], [0.2, -0.3]], delay=1e-6)
        seed = State(loop, np.array([0.4]))
        trace = Switching().run(
            loop, 0.001, initial=seed, tones=[Tone(1234, 0.2, phase)], drive=[(0, 2), (step, 1)]
        )
        self.assertEqual(len(trace.switching_times_s), 0)
        f = np.array([0, -1234, 1234, 2040.5, 3981])
        z = 0.2 * np.exp(1j * phase) * a / (a + 1j * w)
        for start in (0.0, 0.000137, 0.0004):

            def reference(t, start=start):
                drive = 2 - (t >= step) + 0.2 * np.sin(w * t + phase)
                x = 3 + (0.4 - 3 - z.imag) * np.exp(-a * t) + (z * np.exp(1j * w * t)).imag
                if t >= step:
                    x += np.expm1(-a * (t - step))
                return np.outer([1, drive, x + 0.2 - 0.3 * drive], np.exp(-2j * np.pi * f * (t - start)))

            expected = quad_vec(reference, start, 0.001, points=[step])[0] / (0.001 - start)
            for signal, row in zip(("bridge", "drive", "output"), expected, strict=True):
                actual = measure_spectrum(trace, f, signal=signal, start_s=start)
                np.testing.assert_allclose(actual, row, atol=2e-12, rtol=0)

    def test_pending_edges_and_partial_intervals(self):
        loop = Loop.from_zpk([], [-1e5], 1e5, delay=1e-6)
        seed = State(loop, np.zeros(1), bridge=-1, drive=-2, pending_s=np.array([0.2e-6, 0.7e-6]))
        trace = Switching().run(loop, 1e-6, initial=seed)
        # The first pending edge is exactly at the start. Include its right limit.
        actual = measure_spectrum(trace, [0.0, 1e6], start_s=0.2e-6)
        s = 2j * np.pi * 1e6
        reference = (1 - 2 * np.exp(-s * 0.5e-6) + np.exp(-s * 0.8e-6)) / (s * 0.8e-6)
        np.testing.assert_allclose(actual, [0.25, reference], atol=1e-14)

    def test_integrator_dc_and_invalid_signal(self):
        loop = Loop.from_ports([[0]], [[1, 0]], [[0], [1]], [[0, -1], [0, 0]])
        trace = Switching().run(loop, 0.002, drive=1)
        self.assertAlmostEqual(measure_spectrum(trace, [0], signal="output", start_s=0.001)[0], 0.0015)
        zpk = Loop.from_zpk([], [-1e5], 1e5, delay=1e-6)
        with self.assertRaises(ValueError):
            measure_spectrum(Switching().run(zpk, 0.001), [1000], signal="output")

    def test_filtered_spectrum_converges_with_independent_replay(self):
        loop = Loop.from_ports(
            [[-1e5, 0], [2e5, -2e5]], [[1e5, 0], [0, 1e4]], [[0, 1], [1, 0]], [[0, -1], [0, 0]], delay=1e-6
        )
        trace = Switching().run(loop, 0.001, tones=[Tone(1000, 0.1), Tone(19000, 0.01)])
        f = np.array([0.0, 1000.0, 2000.0, 19000.0])
        exact = measure_spectrum(trace, f, signal="output")
        errors = []
        for rate in (2e6, 20e6):
            wave = trace.sample(rate)
            t = np.r_[wave.time_s, trace.duration_s]
            x = np.r_[wave.output, trace.final_state.x[0]]
            approx = np.trapezoid(x * np.exp(-2j * np.pi * f[:, None] * t), t, axis=1) / trace.duration_s
            errors.append(np.max(abs(exact - approx)))
        self.assertLess(errors[1], errors[0] / 5)
        self.assertLess(errors[1], 1e-6)


class DistortionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.loop = Loop.from_ports(
            [[-2e6, 0], [1e6, -1e6]], [[2e6, 0], [0, 0]], [[0, 1], [0, 0]], [[0, -1], [1, 0]], delay=300e-9
        )
        cls.duties = np.linspace(0.2, 0.8, 17)
        cls.cycles = [c for (c,) in Analytic().solve(cls.loop, cls.duties)]
        cls.branch = Branch(cls.cycles)
        cls.model = DistortionModel(cls.branch)
        cls.single = Switching().run(cls.loop, 0.006, initial=cls.cycles[8], tones=[Tone(1000, 0.32783002)])

    def test_coherent_measurement_and_archived_two_pole_reference(self):
        pair = Switching().run(
            self.loop, 0.006, initial=self.cycles[8], tones=[Tone(19000, 0.25948633), Tone(20000, 0.2591888)]
        )
        drive = [0.25948633, 0.2591888]
        for trace, metric, predicted, observed in (
            (self.single, measure_thd, self.model.predict_thd(1000, drive=0.32783002), -57.63),
            (
                pair,
                measure_imd,
                self.model.predict_imd([19000, 20000], drive=drive, bandwidth_hz=22000),
                -51.19,
            ),
        ):
            self.assertAlmostEqual(predicted.db, observed, delta=0.01)
            for start in (0.002, 0.004):
                r = metric(trace, self.branch, start_s=start, bandwidth_hz=22000)
                self.assertTrue(r.valid and r.mode.on_branch)
                np.testing.assert_array_equal(predicted.frequencies_hz, r.frequencies_hz)
                self.assertAlmostEqual(r.db, observed, delta=0.01)
        np.testing.assert_array_equal(r.frequencies_hz, [19000, 20000, 1000, 18000, 21000])
        np.testing.assert_array_equal(r.products, [[-1, 1], [2, -1], [-1, 2]])

    def test_prediction_consistent_across_realizations_and_grid_refinement(self):
        zpk = Loop.from_zpk([], [-2e6, -1e6], 2e12, delay=300e-9)
        refined = DistortionModel(branch(zpk, np.linspace(0.2, 0.8, 33)))
        self.assertAlmostEqual(
            self.model.predict_thd(1000, modulation=0.25).db,
            refined.predict_thd(1000, modulation=0.25).db,
            delta=0.002,
        )
        with self.assertRaises(ValueError):
            self.model.predict_thd(1000, modulation=0.65)
        with self.assertRaises(ValueError):
            self.model.predict_imd([1000, 2000], modulation=[0.1, 0.1])
        with self.assertRaises(ValueError):
            DistortionModel(Branch(self.cycles[9:]))

    def test_ncore_high_branch_matches_archived_slew_prediction(self):
        loop = fixture_loop(*reconstructed(NCORE))
        model = DistortionModel(branch(loop, above_hz=350e3))
        estimate = model.predict_imd([19000, 20000], modulation=[0.2, 0.2], bandwidth_hz=22000)
        self.assertAlmostEqual(estimate.db, -111.13, delta=0.01)

    def test_independent_frequency_sweep_preserves_order_and_failures(self):
        f = [1500.0, 6100.0, 1000.0, 1500.0]
        results = thd_sweep(self.branch, f, 0.2, settle_s=0.001)
        self.assertTrue(all(x.valid for x in results))
        self.assertEqual([x.frequencies_hz[0] for x in results], f)
        self.assertEqual(results[0].db, results[-1].db)
        partial = thd_sweep(self.branch, f, 0.2, settle_s=0.001, switching=Switching(max_events=1))
        self.assertTrue(all(not x.valid and x.status == Status.EVENT_LIMIT for x in partial))

    def test_prediction_tracks_switching_on_reference_loops(self):
        for params in (AES_FIRST, AES_SECOND):
            loop = fixture_loop(*reconstructed(params))
            expected = branch(loop, np.linspace(0.12, 0.88, 33))
            model = DistortionModel(expected)
            f = np.array([1000.0, 6000.0, 15000.0])
            for modulation in (0.05, 0.6):
                drive = modulation * abs(loop.response(f) + model._k)
                estimate = model.predict_thd(f, drive=drive, harmonics=3)
                for i in range(len(f)):
                    end = 0.002 + 4 / f[i]
                    trace = Switching().run(loop, end, initial=expected.idle, tones=[Tone(f[i], drive[i])])
                    actual = measure_thd(trace, expected, start_s=0.002, signal="bridge", harmonics=3)
                    self.assertAlmostEqual(estimate.db[i], actual.db, delta=0.1)

    def test_products_shift_one_another_at_high_distortion(self):
        # Treating each product alone is off by half a decibel here.
        for f in (1000.0, 6000.0):
            drive = 0.55 * abs(self.loop.response(f) + self.model._k)
            trace = Switching().run(
                self.loop, 0.002 + 4 / f, initial=self.branch.idle, tones=[Tone(f, drive)]
            )
            actual = measure_thd(trace, self.branch, start_s=0.002, signal="bridge")
            self.assertGreater(actual.db, -42)
            for harmonics in (3, 5, 9):  # The reported lines must not change the solution.
                estimate = self.model.predict_thd(f, drive=drive, harmonics=harmonics)
                self.assertAlmostEqual(estimate.amplitudes[2], actual.amplitudes[2], delta=2e-6)
            self.assertAlmostEqual(self.model.predict_thd(f, drive=drive).db, actual.db, delta=0.01)

    def test_requests_are_checked_before_results(self):
        failed = replace(self.single, status=Status.EVENT_LIMIT)
        with self.assertRaises(ValueError):
            measure_thd(failed, self.branch, signal="nonsense")
        zpk = Loop.from_zpk([], [-1e5], 1e5, delay=1e-6)
        with self.assertRaises(ValueError):
            measure_thd(Switching(max_events=3).run(zpk, 0.001, tones=[Tone(1000, 0.1)]), branch(zpk))
        # Inclusive limits, although 148.5 / 29.7 rounds to just below 5.
        self.assertEqual(len(self.model.predict_thd(29.7, drive=0.1, bandwidth_hz=148.5).amplitudes), 5)
        high = 1037.0
        low = high * 19 / 20
        pair = self.model.predict_imd([low, high], drive=[0.1, 0.1], bandwidth_hz=2 * high - low)
        self.assertIn([-1, 2], pair.products.tolist())

    def test_invalid_is_not_zero_or_confused_with_mode(self):
        for trace, start, reason in (
            (self.single, 0.0021, "incoherent_window"),
            (replace(self.single, status=Status.EVENT_LIMIT), 0, "incomplete"),
            (replace(self.single, numerically_uncertain=True), 0.002, "numerically_uncertain"),
        ):
            r = measure_thd(trace, self.branch, start_s=start)
            self.assertFalse(r.valid)
            self.assertTrue(np.isnan(r.ratio))
            self.assertEqual(r.reason, reason)
        wrong = Branch(replace(c, frequency_hz=c.frequency_hz / 20) for c in self.cycles)
        bad = measure_thd(self.single, wrong)
        self.assertIs(bad.mode.status, ModeStatus.OFF_BRANCH)
        self.assertEqual(bad.reason, "mode")
        self.assertFalse(bad.valid)
        self.assertTrue(measure_thd(replace(self.single, sensitivity_gain=1e9), self.branch).valid)
