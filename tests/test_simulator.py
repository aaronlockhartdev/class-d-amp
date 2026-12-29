import unittest

import numpy as np

from experiments.reference_loops import fixture_loop
from socd.sim import Loop, SolverOptions, SolveStatus, StabilityStatus

# LC filter and fbn_example from ac7bc18:JupyterLab/linear_func.ipynb.
NUMERATOR = [0.18, 7.7088e-7, 7.2867168e-13]
DENOMINATOR = [1.0, 1.178868e-5, 5.436534768e-11, 1.009909296e-16, 3.6725052672e-23]
DELAY = 160e-9
DUTIES = [0.1, 0.2, 0.3, 0.4, 0.5]
LOOP = fixture_loop(NUMERATOR, DENOMINATOR, DELAY)


class SimulatorTests(unittest.TestCase):
    def test_historical_sweep_and_single_point_agree(self):
        settings = SolverOptions(harmonics=300)
        result = LOOP.solve(DUTIES, options=settings).branches[0]
        self.assertEqual(result.frequency_hz.shape, (5,))
        np.testing.assert_allclose(result.frequency_hz, [233192, 341903, 404756, 438518, 449239], atol=2)
        np.testing.assert_allclose(result.dc_input, [-.00274, -.0020093, -.001337, -.00066894, 0], atol=2e-7)
        np.testing.assert_allclose(result.dc_gain, [238.71, 293.36, 299.33, 299.18, 298.87], atol=.02)
        point, = LOOP.solve(options=settings).branches
        self.assertEqual(point.frequency_hz.shape, (1,))
        self.assertEqual(point.status.item(), SolveStatus.OK)
        self.assertTrue(point.stable.item())
        self.assertAlmostEqual(point.dc_gain.item(), result.dc_gain[-1])
        self.assertAlmostEqual(point.spectral_radius.item(), result.spectral_radius[-1])

    def test_batch_and_skipped_stability(self):
        batch = fixture_loop([NUMERATOR, [0, 0, 0]], DENOMINATOR, DELAY)
        solutions = batch.solve(DUTIES, options=SolverOptions(stability=False))
        self.assertEqual(solutions.status.shape, (2, 5))
        np.testing.assert_array_equal(solutions.status[1], SolveStatus.NO_BRACKET)
        result, = solutions.branches
        self.assertEqual(result.loop_index, 0)
        self.assertAlmostEqual(result.frequency_hz[-1], 449239, delta=2)
        self.assertTrue(np.isnan(result.spectral_radius).all())
        np.testing.assert_array_equal(result.stability_status, StabilityStatus.SKIPPED)
        self.assertEqual(batch.solve().status.shape, (2, 1))

    def test_explicit_single_row_keeps_batch_axis(self):
        for batch in (
            fixture_loop([NUMERATOR], DENOMINATOR, DELAY),
            fixture_loop(NUMERATOR, [DENOMINATOR], DELAY),
            fixture_loop(NUMERATOR, DENOMINATOR, [DELAY]),
        ):
            with self.subTest(batch=batch):
                point = batch.solve()
                self.assertEqual(point.status.shape, (1, 1))
                self.assertAlmostEqual(point.branches[0].frequency_hz[0], 449239, delta=2)
                self.assertEqual(batch.solve(DUTIES).status.shape, (1, len(DUTIES)))
                result = batch.characterize(mode="screen")
                self.assertEqual(result.idle_frequency_hz.shape, (1,))
                self.assertEqual(result.sweep.duties.shape[0], 1)

    def test_local_gain_requires_no_neighbours(self):
        result = LOOP.solve(DUTIES, options=SolverOptions(frequency_range_hz=(3e5, 1e6))).branches[0]
        np.testing.assert_array_equal(result.duties, DUTIES[1:])
        self.assertTrue(np.isfinite(result.dc_gain).all())

    def test_missing_idle(self):
        result = LOOP.solve(DUTIES, options=SolverOptions(frequency_range_hz=(1e3, 4e5)))
        self.assertEqual(result.status[-1], SolveStatus.NO_BRACKET)
        self.assertEqual(result.status[0], SolveStatus.OK)
        self.assertAlmostEqual(result.branches[0].frequency_hz[0], 233192, delta=2)

    def test_competing_idle_roots_are_not_silently_selected(self):
        result = LOOP.solve(options=SolverOptions(frequency_range_hz=(1e3, 1e7)))
        self.assertEqual(result.status.item(), SolveStatus.OK)
        self.assertGreater(len(result.branches), 1)

    def test_unachievable_root_tolerance_reports_nonconvergence(self):
        result = LOOP.solve(options=SolverOptions(frequency_rtol=1e-20))
        self.assertEqual(result.status.item(), SolveStatus.NOT_CONVERGED)
        self.assertFalse(result.branches)

    def test_immutable_zpk(self):
        poles = np.array([-1 + 2j, -1 - 2j])
        loop = Loop.from_zpk([], poles, gain=3)
        np.testing.assert_allclose(loop.gain, 3)
        np.testing.assert_allclose(loop.poles, [-1+2j, -1-2j])
        with self.assertRaises(ValueError):
            loop.poles[0] = 7
        with self.assertRaises(ValueError):
            Loop.from_zpk([], [1j], 1)
        with self.assertRaises(AttributeError):
            loop.delay = 1

    def test_batched_zpk_and_overrides(self):
        poles = [[-1 + 2j, -1 - 2j], [-2, -3]]
        for zeros in ([-4], [[-4]], [[-4], [-4]]):
            loop = Loop.from_zpk(zeros, poles, [2, 3], [0., 1e-6])
            np.testing.assert_allclose(loop.gain, [2, 3])
            np.testing.assert_allclose(loop.poles, poles)
            np.testing.assert_array_equal(loop.delay, [0., 1e-6])
        loop = Loop.from_zpk([[]], [-2], [1])
        self.assertEqual(loop.zeros.shape, (1, 0))

    def test_solver_options_are_per_analysis(self):
        options = SolverOptions(stability=False, harmonics=1)
        coarse, = LOOP.solve(options=options).branches
        exact, = LOOP.solve().branches
        self.assertTrue(exact.stable.item())
        self.assertGreater(coarse.frequency_hz.item() - exact.frequency_hz.item(), 1e4)
        self.assertEqual(coarse.stability_status.item(), StabilityStatus.SKIPPED)
        self.assertEqual(options.harmonics, 1)
        with self.assertRaises(AttributeError):
            options.harmonics = 2
        with self.assertRaises(TypeError):
            Loop.from_zpk([], [-1], 1., harmonics=1)

    def test_precision_options(self):
        self.assertEqual(SolverOptions().precision, "double")
        LOOP.solve(options=SolverOptions(precision="mixed"))
        for precision in ("single", 1):
            with self.assertRaisesRegex(ValueError, "precision"):
                SolverOptions(precision=precision)

    def test_sampling_defaults_and_overrides(self):
        options = SolverOptions(waveform_points=64, max_logit_step=.12, cuda_batch_size=8, cuda_workspace_mib=256)
        self.assertEqual((options.waveform_points, options.max_logit_step), (64, .12))
        self.assertEqual((options.cuda_batch_size, options.cuda_workspace_mib), (8, 256))
        fine, = LOOP.solve(.3, options=SolverOptions(waveform_points=256)).branches
        coarse, = LOOP.solve(.3, options=SolverOptions(waveform_points=16)).branches
        self.assertLess(fine.threshold_clearance.item(), coarse.threshold_clearance.item())
        self.assertEqual(SolverOptions().waveform_points, 96)
        sparse = LOOP.characterize((.3, .7), mode="screen", duty_points=3, options=SolverOptions(max_logit_step=1.))
        np.testing.assert_allclose(sparse.sweep.duties, [.3, .5, .7])
        self.assertGreater(LOOP.characterize((.3, .7), mode="screen").diagnostics.evaluations, 3)
        coarse = LOOP.characterize((.3, .7), min_duty_step=.1)
        strict = LOOP.characterize((.3, .7), refinement_scale=.5)
        loose = LOOP.characterize((.3, .7), refinement_scale=2.)
        self.assertLess(coarse.diagnostics.evaluations, loose.diagnostics.evaluations)
        self.assertLess(loose.diagnostics.evaluations, strict.diagnostics.evaluations)

    def test_invalid_inputs(self):
        for call in (
            lambda: Loop.from_zpk([], [-1], 1j), lambda: Loop.from_zpk([1], [], 1),
            lambda: Loop.from_zpk([], [-1], 1, -1), lambda: Loop.from_zpk([], [-1], 1, [[1]]),
            lambda: Loop.from_zpk([], [np.inf, -1], 1), lambda: Loop.from_zpk([], [np.nan], 1),
            lambda: LOOP.solve([]), lambda: LOOP.solve([.5, .5]),
            lambda: LOOP.characterize(target_frequency_hz=-1),
            lambda: Loop.from_zpk([], [[1j], [-1j]], 1),
            lambda: Loop.from_zpk([], [-1], [[1]]),
            lambda: Loop.from_zpk([[-1], [-2]], [-1], [1, 2, 3]),
            lambda: LOOP.characterize((0, .95)), lambda: LOOP.characterize((.05, 1)),
            lambda: LOOP.characterize(mode='typo'), lambda: SolverOptions(harmonics=0),
            lambda: SolverOptions(cuda_batch_size=0), lambda: SolverOptions(cuda_workspace_mib=4097),
            lambda: SolverOptions(waveform_points=33), lambda: SolverOptions(waveform_points=272),
            lambda: LOOP.characterize(duty_points=1), lambda: LOOP.characterize(audio_points=1),
            lambda: SolverOptions(max_logit_step=0), lambda: LOOP.characterize(min_duty_step=0),
            lambda: LOOP.characterize(refinement_scale=np.nan),
        ):
            with self.assertRaises(ValueError):
                call()
