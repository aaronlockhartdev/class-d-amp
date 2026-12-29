"""Run against CPU by default; SOCD_TEST_CUDA=1 also requires a real CUDA device."""
import os
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from test_adaptive import resonant_loop
from test_putzeys import periodic_voltage
from test_simulator import DELAY, DENOMINATOR, LOOP, NUMERATOR

from experiments.reference_loops import (
    NCORE,
    cascade,
    direct_input,
    figure2,
    fixture_loop,
    philips_ucd,
    reconstructed,
)
from socd.sim import Amplifier, Loop, SolverOptions, SolveStatus, StabilityStatus


class BackendContract(unittest.TestCase):
    settings = SolverOptions(frequency_points=97, harmonics=151)

    def test_batch_rows_match_independent_cpu_calls(self):
        # Mix padded orders, a failed row, and a narrow resonance with extra grid points.
        num, den = resonant_loop()
        nums = np.array([np.pad(NUMERATOR, (0, 2)), np.zeros(5), num])
        dens = np.array([np.pad(DENOMINATOR, (0, 2)), den, den])
        for indices in ([0, 1, 2], [2, 0], [0]):
            batch = fixture_loop(nums[indices], dens[indices], DELAY)
            duties = [.3, .5, .7]
            result = batch.solve(duties, options=self.settings)
            self.assertEqual(result.status.shape, (len(indices), 3))
            for i, j in enumerate(indices):
                ref = fixture_loop(nums[j], dens[j], DELAY).solve(duties, options=replace(self.settings, backend="cpu"))
                np.testing.assert_array_equal(result.status[i], ref.status)
                runs = [b for b in result.branches if b.loop_index == i]
                for run, expected in zip(runs, ref.branches, strict=True):
                    for field in ("status", "stability_status", "duties"):
                        np.testing.assert_array_equal(getattr(run, field), getattr(expected, field))
                    for field in ("frequency_hz", "dc_input", "dc_gain", "edge_slope_per_period",
                                  "threshold_clearance", "refined_frequency_hz", "spectral_radius", "decay_time_s"):
                        np.testing.assert_allclose(getattr(run, field), getattr(expected, field),
                                                   rtol=1e-7, atol=1e-10, equal_nan=True, err_msg=field)

    def test_broadcast_delays_against_independent_periodic_solution(self):
        num, den = figure2(4)
        settings = replace(self.settings, harmonics=600)
        for delays in ([150e-9, 160e-9], [160e-9, 150e-9]):
            result = fixture_loop(num.coef, den.coef, delays).solve([.1, .5, .9], options=settings)
            for sweep, delay in zip(result.branches, delays, strict=True):
                self.assertTrue(sweep.valid.all())
                for h, f, dc in zip(sweep.duties, sweep.frequency_hz, sweep.dc_input, strict=True):
                    rise, fall = periodic_voltage(num, den, delay, f, h, np.array([0., h]))
                    self.assertAlmostEqual(rise, fall, delta=1e-8)
                    self.assertAlmostEqual(dc, -(2 * h - 1) * num(0) / den(0) - rise, delta=1e-8)

    def test_order_twelve_factors_and_derivative(self):
        physical, factored = cascade(12)
        ref, = physical.solve([.3, .5], options=replace(self.settings, backend="cpu")).branches
        branch, = factored.solve([.3, .5], options=self.settings).branches
        self.assertTrue(branch.stable.all())
        np.testing.assert_allclose(branch.frequency_hz, [409508, 450592], atol=2)
        np.testing.assert_allclose(branch.dc_gain, [5.22588, 4.20723], rtol=.002)
        for field in ("frequency_hz", "dc_input", "dc_gain", "spectral_radius"):
            np.testing.assert_allclose(getattr(branch, field), getattr(ref, field), rtol=1e-7)

    def test_analytic_feedthrough(self):
        h = np.array([.2, .5, .8])
        result = fixture_loop([1e6, -1], [0, 1]).solve(h, options=replace(self.settings, harmonics=3000)).branches[0]
        np.testing.assert_allclose(result.frequency_hz, 1e6 * h * (1 - h), atol=40)
        np.testing.assert_allclose(result.dc_input, 2 * h - 1, atol=1e-10)
        np.testing.assert_allclose(result.dc_gain, 1, atol=1e-9)
        drift = StabilityStatus.NO_DC_EQUILIBRIUM
        np.testing.assert_array_equal(result.stability_status, [drift, StabilityStatus.STABLE, drift])
        np.testing.assert_array_equal(result.valid, [False, True, False])
        self.assertAlmostEqual(result.refined_frequency_hz[1], 250000)

    def test_redundant_and_incompatible_integrators(self):
        b = np.array([[[1., -1.], [1., -1.]], [[1., -1.], [1., -2.]]])*1e6
        amp = Amplifier(np.zeros((2, 2)), b, [[.5, .5], [0, 0]], [[-1, 0], [1, 0]])
        family, incompatible = amp.solve(.3, options=self.settings)
        self.assertFalse(family.unresolved)
        self.assertFalse(incompatible.dc_compatible)
        point, = family.points
        self.assertEqual(point.stability_status, StabilityStatus.MARGINAL)
        self.assertAlmostEqual(point.frequency_hz, 227500.)
        for mode in ("screen", "adaptive"):
            r = amp.characterize((.48, .52), mode=mode, options=replace(self.settings, harmonics=1000))
            np.testing.assert_array_equal(r.full_duty_coverage, [True, False])
            self.assertFalse(r.sweep.stable.any())
            self.assertEqual(r.sweep.stability_status[0, 0], StabilityStatus.MARGINAL)
            self.assertEqual(r.sweep.status[1, 0], SolveStatus.NO_DC_EQUILIBRIUM)

    def test_driven_and_disconnected_integrators_in_one_batch(self):
        amp = Amplifier([[0]], [[[1e6, -2e6]], [[1e6, 0]]], [[1], [0]], [[-1, 0], [1, 0]])
        for mode in ("screen", "adaptive"):
            result = amp.characterize((.35, .65), mode=mode, options=replace(self.settings, harmonics=1000))
            np.testing.assert_array_equal(result.full_duty_coverage, [True, False])
            sw = result.sweep
            h = sw.duties[0, sw.valid[0]]
            np.testing.assert_allclose(sw.refined_frequency_hz[0, sw.valid[0]], 1e6*h*(1-h), rtol=1e-10)
            np.testing.assert_array_equal(sw.stable[0, sw.valid[0]], True)
            self.assertEqual(sw.status[1, 0], SolveStatus.NO_DC_EQUILIBRIUM)
            self.assertEqual(sw.stability_status[1, 0], StabilityStatus.NO_DC_EQUILIBRIUM)

    def test_repeated_probes_match_full_scans(self):
        loop = fixture_loop(*reconstructed(NCORE))
        probe = self.settings._backend.prepare_probe(loop._circuits, self.settings)
        for duty in (.5, .1, .3, .5):
            frequencies, failed = probe(duty)
            scan = loop.solve(duty, options=self.settings)
            self.assertEqual(failed, scan.status.item() == SolveStatus.NOT_CONVERGED)
            np.testing.assert_allclose(frequencies, [b.frequency_hz.item() for b in scan.branches], rtol=1e-9)
        strict = replace(self.settings, frequency_rtol=1e-20)
        roots, failed = strict._backend.prepare_probe(LOOP._circuits, strict)(.5)
        self.assertTrue(failed)
        self.assertFalse(roots.size)
    def test_common_input_modes(self):
        amp = direct_input(NCORE)
        result = amp.solve(input_voltage=.1, options=self.settings)
        np.testing.assert_allclose([p.duty for p in result.points], [.523319, .549641, .549895], atol=1e-6)
        self.assertEqual([p.stable for p in result.points], [True, False, True])
        driven = Amplifier([[0]], [[1e6, -1e6]], [[1], [0]], [[-1, 0], [1, 0]])
        point, = driven.solve(input_voltage=.5, options=self.settings).points
        self.assertAlmostEqual(point.duty, .75)
        self.assertAlmostEqual(point.frequency_hz, 187500.)

    def test_state_space_hidden_mode_survives_both_scans(self):
        # The invisible second state cannot affect switching times but grows
        # by exp(p*T) over a cycle. Reducing the transfer function loses it.
        a = [np.diag([-1e5, p]) for p in (-2e5, 1e5)]
        loop = Loop(a, [1e5, 0], [1, 0], delay=1e-6)
        for br, pole in zip(loop.solve(options=self.settings).branches, (-2e5, 1e5), strict=True):
            np.testing.assert_allclose(br.spectral_radius, np.exp(pole / br.refined_frequency_hz))
        for mode in ('screen', 'adaptive'):
            r = loop.characterize((.4, .6), mode=mode, options=self.settings)
            for i, pole in enumerate((-2e5, 1e5)):
                np.testing.assert_allclose(r.sweep.spectral_radius[i],
                                           np.exp(pole / r.sweep.refined_frequency_hz[i]), rtol=1e-8)
            self.assertTrue(r.sweep.stable[0, 0])
            self.assertFalse(r.sweep.stable[1, 0])

    def test_ambiguity_reverse_crossing_and_rejected_candidate(self):
        loop = fixture_loop(*reconstructed(NCORE))
        self.assertEqual(len(loop.solve(options=self.settings).branches), 3)
        branches = loop.solve([.1, .3, .5], options=self.settings, include_invalid=True).branches
        self.assertEqual(len(branches), 3)
        np.testing.assert_allclose([b.refined_frequency_hz[-1] for b in branches], [25585, 68210, 496146], atol=2)
        np.testing.assert_allclose([b.spectral_radius[-1] for b in branches], [.17695, 35.81925, .92064], atol=1e-5)
        self.assertEqual(branches[1].status[0], SolveStatus.INVALID_WAVEFORM)
        reverse = loop.solve(options=self.settings).branches[1]
        self.assertEqual(reverse.stability_status.item(), StabilityStatus.UNSTABLE)
        self.assertAlmostEqual(reverse.frequency_hz.item(), branches[1].frequency_hz[-1], delta=1e-4)

    def test_no_bracket_and_unresolved_are_distinct(self):
        missing = replace(self.settings, frequency_range_hz=(1e3, 4e5))
        result = LOOP.solve([.1, .5, .9], options=missing)
        np.testing.assert_array_equal(result.status, [SolveStatus.OK, SolveStatus.NO_BRACKET, SolveStatus.OK])
        self.assertEqual(len(result.branches), 2)
        unresolved = LOOP.solve(options=replace(self.settings, frequency_rtol=1e-20))
        self.assertEqual(unresolved.status.item(), SolveStatus.NOT_CONVERGED)
        self.assertFalse(unresolved.branches)

    def test_compact_screen_preserves_selection_and_competitor_flags(self):
        loop = fixture_loop(*reconstructed(NCORE))
        for target, bounds, mode, stability in [
            (500e3, (.1, .9), 'screen', True), (26e3, (.35, .7), 'screen', True),
            (68e3, (.6, .7), 'screen', True), (None, (.3, .7), 'screen', True),
            (500e3, (.2, .8), 'screen', False), (500e3, (.2, .8), 'adaptive', True),
        ]:
            options = replace(self.settings, stability=stability)
            kw = {'mode': mode, 'options': options, 'target_frequency_hz': target}
            full = loop.characterize(bounds, **kw)
            with patch('socd.sim._branches._runs', side_effect=AssertionError('linked branches')):
                compact = loop.characterize(bounds, include_branches=False, **kw)
            self.assertIsNone(compact.branches)
            for key in ('has_competitor', 'has_stable_competitor', 'selection_required', 'converged'):
                self.assertEqual(getattr(full, key), getattr(compact, key))
            for field, values in vars(full.sweep).items():
                np.testing.assert_array_equal(values, getattr(compact.sweep, field), err_msg=field)

    def test_compact_modal_population_and_empty_rows(self):
        gains = np.ones(32)
        gains[::5] = 0
        loop = Loop.from_zpk(LOOP.zeros, LOOP.poles, LOOP.gain * gains, LOOP.delay)
        kw = {'options': self.settings, 'mode': 'screen'}
        full = loop.characterize(**kw)
        compact = loop.characterize(include_branches=False, **kw)
        for field, values in vars(full.sweep).items():
            np.testing.assert_array_equal(values, getattr(compact.sweep, field), err_msg=field)
        np.testing.assert_array_equal(full.has_stable_competitor, compact.has_stable_competitor)

    def test_selection_and_competition(self):
        loop = fixture_loop(*reconstructed(NCORE))
        missing = loop.characterize((.3, .7), options=self.settings, mode="screen")
        self.assertTrue(missing.selection_required)
        self.assertFalse(missing.full_duty_coverage)
        self.assertTrue(np.isnan(missing.idle_frequency_hz))
        self.assertEqual(len(missing.branches), 3)
        for target in (26e3, 68e3, 500e3):
            r = loop.characterize((.3, .7), options=self.settings, mode="screen", target_frequency_hz=target)
            self.assertTrue(r.has_competitor and r.has_stable_competitor)
            self.assertFalse(r.selection_required)
            self.assertAlmostEqual(r.idle_frequency_hz, target, delta=5e3)
            selected = min(r.branches, key=lambda b: abs(b.frequency_hz[len(b.duties) // 2] - target))
            np.testing.assert_array_equal(r.sweep.frequency_hz, selected.frequency_hz)
            np.testing.assert_array_equal(r.sweep.spectral_radius, selected.spectral_radius)

    def test_complementary_duties_share_every_mode(self):
        loop = fixture_loop(*reconstructed(NCORE))
        duties = [.1, .3, .5, .7, .9]
        solutions = loop.solve(duties, include_invalid=True, options=self.settings)
        self.assertEqual(len(solutions.branches), 3)
        for run in solutions.branches:
            np.testing.assert_array_equal(run.duties, duties)
            np.testing.assert_array_equal(run.dc_input, -run.dc_input[::-1])
            for field in ("frequency_hz", "dc_gain", "edge_slope_per_period", "threshold_clearance",
                          "status", "stability_status", "multipliers", "spectral_radius", "decay_time_s"):
                values = getattr(run, field)
                np.testing.assert_array_equal(values, values[::-1], err_msg=field)

    def test_asymmetric_requests_preserve_labels_and_gaps(self):
        duties = [.1, .35, .6, .9]
        run, = LOOP.solve(duties, options=self.settings).branches
        np.testing.assert_array_equal(run.duties, duties)
        self.assertEqual(run.dc_input[0], -run.dc_input[-1])
        missing = replace(self.settings, frequency_range_hz=(1e3, 4e5))
        split = LOOP.solve([.1, .9], options=missing)
        self.assertEqual([r.duty_range for r in split.branches], [(.1, .1), (.9, .9)])
        for bounds in ((.1, .8), (.2, .9), (.55, .85)):
            r = LOOP.characterize(bounds, mode="screen", options=self.settings)
            h = r.sweep.duties
            self.assertEqual(r.sweep.duty_range, bounds)
            self.assertTrue(np.all(np.diff(h) > 0))
            self.assertTrue(np.isin(np.linspace(*bounds, 9), h).all())
            np.testing.assert_array_equal(r.branches[0].duties, h)
            np.testing.assert_array_equal(r.sweep.dc_input, r.branches[0].dc_input)
            self.assertAlmostEqual(r.min_frequency_hz, r.sweep.frequency_hz.min())
            self.assertAlmostEqual(r.max_frequency_hz, r.sweep.frequency_hz.max())

    def test_sampling_overrides(self):
        grid = {"duty_points": 6, "audio_points": 37, "min_duty_step": .005,
                "refinement_scale": 2., "max_evaluations": 120}
        for points in (16, 64, 256):
            with self.subTest(points=points):
                options = replace(self.settings, waveform_points=points, max_logit_step=.3)
                r = LOOP.characterize((.3, .68), options=options, **grid)
                ref = LOOP.characterize((.3, .68), options=replace(options, backend="cpu"), **grid)
                np.testing.assert_array_equal(r.sweep.duties, ref.sweep.duties)
                np.testing.assert_array_equal(r.sweep.stability_status, ref.sweep.stability_status)
                for field in ("dc_gain", "edge_slope_per_period", "threshold_clearance", "spectral_radius"):
                    np.testing.assert_allclose(getattr(r.sweep, field), getattr(ref.sweep, field), rtol=1e-7)

    def test_resolution_levels_padding_and_budget(self):
        batch = fixture_loop([NUMERATOR, [0., 0., 0.]], DENOMINATOR, DELAY)
        for mode, budget in (("screen", 500), ("adaptive", 500), ("adaptive", 20)):
            settings = replace(self.settings, stability=False)
            r = batch.characterize((.3, .7), options=settings, mode=mode, max_evaluations=budget)
            ref = LOOP.characterize((.3, .7), options=replace(settings, backend="cpu"),
                                    mode=mode, max_evaluations=budget)
            np.testing.assert_array_equal(r.diagnostics.refinement_complete, [budget != 20, True])
            np.testing.assert_array_equal(r.full_duty_coverage, [budget != 20, False])
            np.testing.assert_array_equal(r.sweep.stability_status, StabilityStatus.SKIPPED)
            returned = 2 * r.diagnostics.evaluations[1] - 1
            self.assertTrue(np.isfinite(r.sweep.duties[1, :returned]).all())
            self.assertTrue(np.isnan(r.sweep.duties[1, returned:]).all())
            np.testing.assert_array_equal(r.sweep.duties[0], ref.sweep.duties)
            np.testing.assert_array_equal(r.diagnostics.converged[0], ref.diagnostics.converged)
            for field in ("frequency_change_hz", "dc_input_change", "dc_gain_change"):
                np.testing.assert_allclose(getattr(r.diagnostics, field)[0], getattr(ref.diagnostics, field),
                                           atol=1e-4 if field == "frequency_change_hz" else 1e-7)
            for field in ("dc_gain_ripple_db", "min_audio_loop_gain_db", "peak_dc_nonlinearity"):
                np.testing.assert_allclose(getattr(r, field)[0], getattr(ref, field), atol=1e-9)
            if mode == "screen":
                self.assertEqual([b.loop_index for b in r.branches], [0])


if os.getenv("SOCD_TEST_CUDA") == "1":
    class CudaContract(BackendContract):
        settings = replace(BackendContract.settings, backend="cuda", precision="double")

        def test_device_table_against_numpy(self):
            from socd.sim._backends.cuda import _blocks, _module, _response

            # Different row degrees, a delayed direct term, and a nonuniform extra grid.
            loop = fixture_loop([[1e6, -1., 0.], [1., 0., 0.]], [[0., 1., 0.], [1., 1e-6, 1e-12]],
                        [170e-9, 0.])
            grid = np.geomspace(1e3, 1e6, 37)
            extra = [np.array([1e3, 12345., 23456.]), np.empty(0)]
            (_, _, params), = _blocks(loop._circuits, [(grid, 23)], extra, 1, 0, self.settings)
            table = _response(_module(self.settings.waveform_points), params, grid, 23, extra)[0].get()
            self.assertEqual(table.dtype, np.float64)
            for i, direct in enumerate((1., 0.)):
                f = np.union1d(grid, extra[i])
                s = 2j * np.pi * np.arange(1, 24)[:, None] * f
                ratio = 1 - 1e6/s if i == 0 else -1/(1 + s*1e-6 + s*s*1e-12)
                expected = ((ratio - direct) * np.exp(-loop.delay[i] * s)).imag
                np.testing.assert_allclose(table[i, :, :f.size], expected, rtol=1e-12, atol=1e-13)

        def test_screen_population_against_cpu(self):
            # Nonuniform coefficients, reversed delays, gaps and a partial last tile.
            x = np.linspace(-1., 1., 37)
            num = np.tile(NUMERATOR, (len(x), 1))
            den = np.tile(DENOMINATOR, (len(x), 1))
            num[:, 1] *= 1 + .04*x
            num[1::9] = 0
            den[:, 3] *= 1 - .02*x
            loops = fixture_loop(num, den, DELAY - x*15e-9)
            settings = replace(self.settings, harmonics=193, frequency_points=127, stability=False)
            ref = loops.characterize(mode="screen", options=replace(settings, backend="cpu"))
            gpu = loops.characterize(mode="screen", options=settings)
            for field in ("full_duty_coverage", "converged", "has_competitor"):
                np.testing.assert_array_equal(getattr(gpu, field), getattr(ref, field))
            np.testing.assert_array_equal(gpu.sweep.status, ref.sweep.status)
            self.assertEqual([b.loop_index for b in gpu.branches], [b.loop_index for b in ref.branches])
            for field in ("frequency_hz", "dc_input", "dc_gain", "edge_slope_per_period", "threshold_clearance"):
                np.testing.assert_allclose(getattr(gpu.sweep, field), getattr(ref.sweep, field),
                                           rtol=1e-7, atol=1e-10, err_msg=field)
            for field in ("peak_dc_nonlinearity", "min_audio_loop_gain_db", "dc_gain_ripple_db"):
                np.testing.assert_allclose(getattr(gpu, field), getattr(ref, field), rtol=1e-7, atol=1e-9)
            np.testing.assert_allclose(gpu.worst_duty["min_dc_gain"], ref.worst_duty["min_dc_gain"])

        def test_adaptive_population_with_independent_rounds(self):
            # Different refinement depths, an empty row and competing modes.
            circuits = [(NUMERATOR, DENOMINATOR, DELAY), ([0.], [1.], 0.),
                        philips_ucd(), reconstructed(NCORE)]
            nums, dens, delays = zip(*circuits, strict=True)
            batch = fixture_loop([np.pad(v, (0, 6 - len(v))) for v in nums],
                         [np.pad(v, (0, 6 - len(v))) for v in dens], delays)
            options = {"target_frequency_hz": 500e3, "max_evaluations": 180}
            cpu = batch.characterize(**options)
            gpu_options = SolverOptions(backend="cuda", precision=self.settings.precision)
            gpu = batch.characterize(**options, options=gpu_options)
            np.testing.assert_array_equal(gpu.diagnostics.evaluations, cpu.diagnostics.evaluations)
            self.assertEqual(gpu.diagnostics.evaluations[2], options["max_evaluations"])
            self.assertGreater(gpu.diagnostics.evaluations[3], gpu.diagnostics.evaluations[0])
            np.testing.assert_array_equal(gpu.diagnostics.refinement_complete, [True, True, False, True])
            np.testing.assert_array_equal(gpu.diagnostics.converged, cpu.diagnostics.converged)
            np.testing.assert_array_equal(gpu.sweep.duties, cpu.sweep.duties)
            np.testing.assert_array_equal(gpu.sweep.status, cpu.sweep.status)
            np.testing.assert_array_equal(gpu.sweep.stability_status, cpu.sweep.stability_status)
            np.testing.assert_allclose(gpu.sweep.spectral_radius, cpu.sweep.spectral_radius, rtol=1e-7)
            np.testing.assert_allclose(gpu.max_spectral_radius, cpu.max_spectral_radius, rtol=1e-7)
            for actual, expected in zip(gpu.branches, cpu.branches, strict=True):
                self.assertEqual(actual.loop_index, expected.loop_index)
                np.testing.assert_array_equal(actual.duties, expected.duties)
                np.testing.assert_allclose(actual.frequency_hz, expected.frequency_hz, rtol=1e-7)

        def test_resonance_packing_restores_original_row_order(self):
            from socd.sim._backends import cuda

            # Scramble resonance widths and delays. Both resolutions include the landmarks.
            frequencies = np.array([130e3, 30e3, 90e3, 60e3])
            resonances = 2*np.pi*frequencies[:, None]*np.array([-.03+1j, -.03-1j])
            poles = np.column_stack((np.tile(LOOP.poles, (4, 1)), resonances))
            zeros = np.column_stack((np.tile(LOOP.zeros, (4, 1)), resonances*1.001))
            loops = Loop.from_zpk(zeros, poles, LOOP.gain, DELAY + np.arange(4)*1e-9)
            options = replace(self.settings, frequency_range_hz=(1e4, 1e6), frequency_points=80,
                              harmonics=50, cuda_batch_size=2)
            for mode in ('screen', 'adaptive'):
                kw = {'mode': mode, 'target_frequency_hz': 5e5, 'max_evaluations': 36}
                with patch.object(cuda, '_response', wraps=cuda._response) as response:
                    gpu = loops.characterize((.25, .75), **kw, options=options)
                self.assertEqual(response.call_count, 2)
                sizes = [len(x) for call in response.call_args_list for x in call.args[-1]]
                self.assertEqual(sizes, sorted(sizes))
                self.assertGreater(sizes[-1], sizes[0])
                cpu = loops.characterize((.25, .75), **kw, options=replace(options, backend='cpu'))
                np.testing.assert_array_equal(gpu.sweep.duties, cpu.sweep.duties)
                np.testing.assert_array_equal(gpu.sweep.status, cpu.sweep.status)
                np.testing.assert_allclose(gpu.sweep.spectral_radius, cpu.sweep.spectral_radius, rtol=1e-7)
                np.testing.assert_allclose(gpu.idle_frequency_hz, cpu.idle_frequency_hz, rtol=1e-7)
                for a, b in zip(gpu.branches, cpu.branches, strict=True):
                    self.assertEqual(a.loop_index, b.loop_index)
                    np.testing.assert_allclose(a.frequency_hz, b.frequency_hz, rtol=1e-7)

        def test_partial_last_block_and_transfer_limit(self):
            from socd.sim._backends import cuda

            batch = fixture_loop(NUMERATOR, DENOMINATOR, np.linspace(140e-9, 180e-9, 5))
            settings = replace(self.settings, harmonics=31, frequency_points=65)
            # Two rows per block for the two-resolution scan, then one last row.
            with patch.object(cuda, "_response", wraps=cuda._response) as response:
                r = batch.characterize((.3, .7), options=replace(settings, cuda_batch_size=2), mode="screen")
            self.assertEqual(response.call_count, 3)  # Nested grids share one response per block.
            ref = batch.characterize((.3, .7), options=replace(settings, backend="cpu"), mode="screen")
            np.testing.assert_allclose(r.sweep.frequency_hz, ref.sweep.frequency_hz, rtol=1e-9)
            np.testing.assert_array_equal(r.sweep.status, ref.sweep.status)
            gpu_options = SolverOptions(backend="cuda", precision=self.settings.precision)
            with self.assertRaisesRegex(MemoryError, "cuda_workspace_mib"):
                batch.solve(options=replace(gpu_options, cuda_workspace_mib=1))
            result = batch.solve(options=replace(gpu_options, cuda_workspace_mib=4))
            self.assertEqual(len(result.branches), 5)

        def test_complementary_duties_near_resonance(self):
            batch = fixture_loop(*resonant_loop(), DELAY)
            options = {"mode": "screen", "target_frequency_hz": 5e5}
            gpu_options = SolverOptions(backend="cuda", precision=self.settings.precision)
            gpu = batch.characterize((.1, .9), **options, options=gpu_options)
            cpu = batch.characterize((.1, .9), **options)
            self.assertGreater(len(gpu.branches), 1)
            for a, b in zip(gpu.branches, cpu.branches, strict=True):
                for field in ("dc_input", "edge_slope_per_period", "threshold_clearance"):
                    np.testing.assert_allclose(getattr(a, field), getattr(b, field), rtol=1e-7, atol=1e-9)

        def test_complementary_duties_with_mixed_feedthrough(self):
            batch = fixture_loop([NUMERATOR, [1e6, -1., 0.], NUMERATOR],
                         [DENOMINATOR, [0., 1., 0., 0., 0.], DENOMINATOR], [DELAY, 0., DELAY])
            result = batch.characterize(mode="screen", options=self.settings)
            np.testing.assert_array_equal(2 * result.diagnostics.evaluations - 1, result.sweep.duties.shape[1])
            ref = batch.characterize(mode="screen", options=replace(self.settings, backend="cpu"))
            for field in ("dc_input", "dc_gain", "edge_slope_per_period", "threshold_clearance", "spectral_radius"):
                np.testing.assert_allclose(getattr(result.sweep, field), getattr(ref.sweep, field),
                                           rtol=1e-7, atol=1e-10, err_msg=field)
            np.testing.assert_array_equal(result.sweep.status, ref.sweep.status)
            np.testing.assert_array_equal(result.sweep.stability_status, ref.sweep.stability_status)

    class CudaMixedContract(CudaContract):
        settings = replace(CudaContract.settings, precision="mixed")

        def test_guard_recovers_sub_float_bracket_and_extreme_scales(self):
            # For one harmonic the Figure 4 edge sum is 1e6/(pi*f) - pi/2.
            # Both ends round to the same FP32 value; scaling also tests under/overflow.
            f = 2e6 / np.pi**2
            num = np.array([1., 1e-55, 1e50])[:, None] * [1e6, -1.]
            loop = fixture_loop(num, [0, 1])
            settings = replace(self.settings, harmonics=1, frequency_points=2,
                               frequency_range_hz=(f*(1-1e-9), f*(1+1e-9)))
            from socd.sim._backends import cuda

            module = cuda._module(self.settings.waveform_points)
            with patch.object(cuda, "_module") as build:
                kernel = build.return_value.get_function
                kernel.side_effect = module.get_function
                result = loop.solve(options=settings)
                kernel.assert_any_call("edge_signs")
                kernel.assert_any_call("verify_edges")
            np.testing.assert_array_equal(result.status, SolveStatus.OK)
            np.testing.assert_allclose([b.frequency_hz.item() for b in result.branches], [f]*3, rtol=1e-10)

        def test_adaptive_feedthrough_matches_double(self):
            loop = fixture_loop([1e6, -1], [0, 1])
            options = SolverOptions(backend="cuda", harmonics=3000)
            ref = loop.characterize(options=options)
            mixed = loop.characterize(options=replace(options, precision="mixed"))
            self.assertFalse(mixed.full_duty_coverage)
            self.assertFalse(mixed.converged)
            self.assertEqual(len(mixed.branches), 1)
            np.testing.assert_array_equal(mixed.sweep.duties, ref.sweep.duties)
            np.testing.assert_allclose(mixed.sweep.frequency_hz, ref.sweep.frequency_hz, rtol=1e-7)
