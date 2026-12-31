"""Set SOCD_TEST_CUDA=1 for parity tests on an NVIDIA GPU."""

import os
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from reference_loops import NCORE, cascade, fixture_loop, reconstructed

from socd.sim import Analytic, Loop, State, Status, Switching, Tone


def circuits():
    return [
        Loop.from_zpk([], [-1e5], 1e5, delay=1e-6),
        Loop.from_ports([[-1e5]], [[1e5, 0]], [[1], [1]], [[0, -1], [0, 0]], delay=1e-6),
        fixture_loop(*reconstructed(NCORE)),
        Loop.from_state_space([[0]], [1e6], [1], -1),
        Loop.from_zpk([], [-2e5], 2e5, delay=1.1e-6),
    ]


class BatchTests(unittest.TestCase):
    def test_cpu_batch_shape_seeds_and_order(self):
        loops = circuits()
        sweeps = Analytic().solve(loops, [0.3, 0.5])
        seeds = [sweep[1][-1] for sweep in sweeps]
        traces = Switching().run(loops, 40e-6, initial=seeds)
        for loop, sweep, seed, trace in zip(loops, sweeps, seeds, traces, strict=True):
            self.assertEqual(len(sweep), 2)
            self.assertIs(seed.state.loop, loop)
            self.assertIs(trace.status, Status.OK)
            np.testing.assert_allclose(trace.frequency_hz, seed.frequency_hz)
        with self.assertRaises(ValueError):
            Switching().run(loops, 0.001, initial=seeds[:-1])

    def test_independent_tone_sweep(self):
        loop = circuits()[1]
        tones = [Tone(f, 0.08) for f in np.geomspace(1000, 20000, 4)]
        seeds = [State(loop, np.zeros(1), tones=(tone,)) for tone in tones]
        for backend in ["cpu", "cuda"] if os.getenv("SOCD_TEST_CUDA") == "1" else ["cpu"]:
            engine = Switching(backend=backend)
            batch = engine.run([loop] * len(seeds), 100e-6, initial=seeds)
            for trace, tone in zip(batch, tones, strict=True):
                single = engine.run(loop, 100e-6, tones=[tone])
                self.assertIs(trace.status, Status.OK)
                self.assertEqual(trace.initial_state.tones, (tone,))
                np.testing.assert_allclose(
                    trace.switching_times_s, single.switching_times_s, atol=1e-12, rtol=0
                )

    def test_double_integrator_has_no_isolated_frequency(self):
        loop = Loop.from_state_space([[0, 1], [0, 0]], [0, 1], [1, 0])
        self.assertEqual(Analytic().solve(loop), ())

    def test_shallow_root_near_modal_condition_limit(self):
        # cond(V) ≈ 99502. A tiny voltage residual used to cost up to 0.005 Hz.
        loop = Loop.from_state_space([[-1e5, 0], [1e5, -100002.01]], [1e5, 0], [0, 1], delay=1e-8)
        # Bisection of the two exponential edge responses with 55-digit decimal arithmetic.
        expected = [391172.509319288, 562996.451067113, 636464.241245095, 649510.532824828, 464905.230427543]
        for backend in ["cpu", "cuda"] if os.getenv("SOCD_TEST_CUDA") == "1" else ["cpu"]:
            rows = Analytic(backend=backend).solve(loop, [0.1, 0.25, 0.4, 0.5, 0.85])
            np.testing.assert_allclose([p.frequency_hz for (p,) in rows], expected, rtol=1e-10)

    def test_bad_modal_scans_retry_together(self):
        from socd.sim import _cpu

        loop = circuits()[1]
        duties = [0.3, 0.5, 0.7]
        expected = Analytic().solve(loop, duties)
        roots = _cpu.roots
        batches = []

        def perturb(jobs, rtol):
            batches.append([job.duty for job in jobs])
            for job, row in zip(jobs, roots(jobs, rtol), strict=True):
                hz, bad = row
                yield ([f * 1.01 for f in hz], bad) if job.diagonal is not None and job.duty != 0.5 else row

        with patch.object(_cpu, "roots", perturb):
            actual = Analytic().solve(loop, duties)
        self.assertEqual(batches, [duties, [0.3, 0.7]])
        for (p,), (q,) in zip(actual, expected, strict=True):
            self.assertEqual(p.duty, q.duty)
            self.assertAlmostEqual(p.frequency_hz, q.frequency_hz, delta=1e-5)

    def test_unusable_candidates_do_not_abort_other_cells(self):
        # An unloaded output filter, with and without damping. Its false sign changes used to raise.
        def lc(load_ohms):
            l, c = 30e-6, 680e-9
            return Loop.from_state_space(
                [[0, -1 / l], [1 / c, -1 / (load_ohms * c)]], [1 / l, 0], [0.1, 0.8], delay=150e-9
            )

        loops = [circuits()[0], lc(1e6), lc(np.inf), lc(8)]
        for backend in ["cpu", "cuda"] if os.getenv("SOCD_TEST_CUDA") == "1" else ["cpu"]:
            rows = Analytic(backend=backend).solve(loops)
            np.testing.assert_array_equal(rows.count, [1, 1, 0, 1])
            self.assertEqual(rows.rejected[0], 0)
            self.assertGreater(rows.rejected[2], 0)
            np.testing.assert_array_equal(rows[::-1].rejected, rows.rejected[::-1])
            (mode,) = rows[1]
            self.assertAlmostEqual(mode.frequency_hz, 35245.6247, delta=1e-3)
            trace = Switching().run(loops[1], 0.001, initial=mode)
            np.testing.assert_allclose(trace.frequency_hz, mode.frequency_hz, rtol=1e-9)

    def test_restart_exactly_at_a_decision(self):
        # The rounded error at such a boundary used to add a zero-width pulse, with status OK.
        modal = Loop.from_zpk([], [-1e5], 1e5, delay=1e-6)
        matrix = Loop.from_state_space([[-1e5, 0], [1e5, -1e5]], [1e5, 0], [0, 1], delay=1e-6)
        instant = Loop.from_zpk([], [-1e6, -2e6, -3e6], 6e18)
        rng = np.random.default_rng(5)
        for backend in ["cpu", "cuda"] if os.getenv("SOCD_TEST_CUDA") == "1" else ["cpu"]:
            engine = Switching(backend=backend)
            for loop in (modal, matrix, instant):
                loops = [loop] * 128
                tones = [(Tone(f, 0.3, p),) for f, p in rng.uniform([1e3, 0], [2e4, 6], (128, 2))]
                full = engine.run(loops, 0.001, tones_by_row=tones)
                cuts = [float(t.comparator_times_s[-3]) for t in full]
                heads = [
                    engine.run(m, cut, tones=tone) for m, cut, tone in zip(loops, cuts, tones, strict=True)
                ]
                marked = sum(h.final_state.on_edge for h in heads)
                self.assertGreater(marked, 0)
                tails = engine.run(loops, 60e-6, initial=[h.final_state for h in heads])
                for h, tail, cut, tone in zip(heads, tails, cuts, tones, strict=True):
                    self.assertIs(tail.status, Status.OK)
                    self.assertGreater(np.diff(tail.comparator_times_s).min(), 1e-9)
                    self.assertAlmostEqual(
                        tail.initial_state.tones[0].phase_rad,
                        (tone[0].phase_rad + 2 * np.pi * tone[0].frequency_hz * cut) % (2 * np.pi),
                        delta=1e-11,
                    )
            # A step at the boundary moves the threshold, so the mark no longer applies.
            head = next(h for h in heads if h.final_state.on_edge)
            stepped = engine.run(loop, 20e-6, initial=head.final_state, drive=0.5)
            self.assertFalse(stepped.initial_state.on_edge)

    def test_threaded_cpu_batches_match_serial(self):
        loops = circuits() * 15
        tones = [(Tone(1000 + i, 0.05),) for i in range(len(loops))]
        serial = Switching(cpu_threads=1).run(loops, 100e-6, tones_by_row=tones)
        threaded = Switching(cpu_threads=4).run(loops, 100e-6, tones_by_row=tones)
        for a, b in zip(serial, threaded, strict=True):
            np.testing.assert_array_equal(a.comparator_times_s, b.comparator_times_s)
            np.testing.assert_array_equal(a.final_state.x, b.final_state.x)

    def test_no_implicit_fallback(self):
        loop = circuits()[0]
        for name in ["auto", "unknown"]:
            with self.assertRaises(ValueError):
                Analytic(backend=name).solve(loop)
            with self.assertRaises(ValueError):
                Switching(backend=name).run(loop, 0.001)


@unittest.skipUnless(os.getenv("SOCD_TEST_CUDA") == "1", "requires CUDA hardware")
class CudaTests(unittest.TestCase):
    def test_indexed_device_and_shared_system_with_distinct_delays(self):
        loop = circuits()[0]
        loops = [loop, replace(loop, delay=2e-6)]
        rows = Analytic(backend="cuda:0").solve(loops, [0.5])
        for item, [(mode,)] in zip(loops, rows, strict=True):
            (expected,) = Analytic().solve(item)
            self.assertAlmostEqual(mode.frequency_hz, expected.frequency_hz, delta=1e-5)
            trace = Switching(backend="cuda:0").run(item, 100e-6, initial=mode)
            np.testing.assert_allclose(trace.frequency_hz, expected.frequency_hz)

    def test_analytic_parity(self):
        loops = circuits()
        duties = [0.3, 0.5, 0.7]
        cpu = Analytic(frequency_points=48).solve(loops, duties)
        gpu = Analytic(backend="cuda", frequency_points=48).solve(loops, duties)
        for a, b in zip(cpu, gpu, strict=True):
            for left, right in zip(a, b, strict=True):
                for p, q in zip(left, right, strict=True):
                    np.testing.assert_allclose(p.frequency_hz, q.frequency_hz, rtol=1e-9)
                    np.testing.assert_allclose(p.dc_gain, q.dc_gain, rtol=1e-7)
                    self.assertEqual(p.stable, q.stable)
                    self.assertEqual(p.state is None, q.state is None)

    def test_mixed_matrix_and_modal_scans(self):
        # Four distinct but closely spaced RC poles, well beyond the modal condition limit.
        rates = 1 / (330e-12 * np.array([1000, 1010, 1020, 1030]))
        a = -np.diag(rates) + np.diag(rates[1:], -1)
        rc = Loop.from_state_space(a, [rates[0], 0, 0, 0], [0, 0, 0, 1], delay=33e-9)
        loops = [
            rc,
            circuits()[0],
            Loop.from_zpk([], [-1e5, -1e5], 1e10, delay=1e-6),
            Loop.from_state_space([[0, 1e6], [0, 0]], [0, 1e6], [1, 1], -1),
            Loop.from_state_space([[0, 1e5], [-1e5, 0]], [0, 1e5], [1, 1], delay=1e-6),
        ]
        # Keep the undamped pair's exact resonance outside the band.
        opts = {"frequency_range_hz": (50e3, 1e6), "frequency_points": 270}
        duties = [0.5, 0.3, 0.8]
        cpu = Analytic(**opts).solve(loops, duties)
        gpu = Analytic(backend="cuda", **opts).solve(loops, duties)
        self.assertAlmostEqual(gpu[0][0][0].frequency_hz, 450517.010151, places=5)
        for left, right in zip(cpu, gpu, strict=True):
            for (p,), (q,) in zip(left, right, strict=True):
                self.assertEqual(p.duty, q.duty)
                np.testing.assert_allclose(p.frequency_hz, q.frequency_hz, rtol=1e-9)
                np.testing.assert_allclose(p.dc_gain, q.dc_gain, rtol=1e-7)
                self.assertEqual(p.stable, q.stable)

    def test_cuda_grid_boundaries_and_hidden_modes(self):
        integrator = Loop.from_state_space([[0]], [1e6], [1], -1)
        for band in ((250e3, 400e3), (1e5, 250e3)):
            (point,) = Analytic(backend="cuda", frequency_range_hz=band).solve(integrator)
            self.assertAlmostEqual(point.frequency_hz, 250e3)
        hidden = Loop.from_state_space(np.diag([-1e5, 1e6]), [1e5, 0], [1, 0], delay=1e-6)
        (point,) = Analytic(backend="cuda").solve(hidden)
        self.assertFalse(point.stable)
        self.assertAlmostEqual(point.frequency_hz, 261913.352888, places=5)

    def test_event_parity(self):
        loops = circuits()
        tones = (Tone(1000, 0.08), Tone(3000, 0.05, 0.2))
        for args in ({}, {"drive": [(0, 0.1), (14e-6, -0.1)], "tones": tones}):
            cpu = Switching().run(loops, 40e-6, **args)
            gpu = Switching(backend="cuda").run(loops, 40e-6, **args)
            for a, b in zip(cpu, gpu, strict=True):
                self.assertIs(a.status, Status.OK)
                self.assertIs(b.status, Status.OK)
                np.testing.assert_allclose(a.comparator_times_s, b.comparator_times_s, atol=1e-12, rtol=0)
                np.testing.assert_allclose(a.final_state.x, b.final_state.x, atol=1e-8)
                self.assertEqual(a.numerically_uncertain, b.numerically_uncertain)
                self.assertEqual(a.matrix_retry, b.matrix_retry)
                np.testing.assert_allclose(a.sensitivity_gain, b.sensitivity_gain, rtol=1e-6, atol=1e-9)

    def test_scalar_rail_uses_closed_form(self):
        loop = Loop.from_state_space([[-1e5]], [1e5], [1], delay=1e-6)
        trace = Switching(backend="cuda", max_windows=1).run(loop, 0.001, drive=1)
        self.assertIs(trace.status, Status.OK)
        self.assertFalse(trace.comparator_times_s.size)
        self.assertAlmostEqual(trace.final_state.x[0], 1)

    def test_repeated_poles(self):
        # A cascade needs t*exp(p*t); independent equal poles do not.
        cascade = Loop.from_state_space([[-1e5, 0], [1e5, -1e5]], [1e5, 0], [0, 1], delay=1e-6)
        parallel = Loop.from_state_space(-1e5 * np.eye(2), [1e5, 1e5], [0.5, 0.5], delay=1e-6)
        [(idle,)], [(seed,)] = Analytic(backend="cuda").solve([parallel, cascade], [0.5])
        self.assertAlmostEqual(idle.frequency_hz, 261913.352888, places=5)
        self.assertAlmostEqual(seed.frequency_hz, 67305.397813, places=5)
        trace = Switching(backend="cuda").run(cascade, 100e-6, initial=seed)
        self.assertIs(trace.status, Status.OK)
        self.assertGreater(trace.frequency_hz.size, 0)
        np.testing.assert_allclose(trace.frequency_hz, seed.frequency_hz, rtol=1e-8)

    def test_mixed_batch_retries(self):
        # Only the faster circuit exceeds the initial 512-event buffer.
        fast = Loop.from_zpk([], [-1e5], 1e5, delay=3e-7)
        slow = circuits()[0]
        loops = [fast, slow]
        cpu = Switching().run(loops, 400e-6)
        self.assertGreater(cpu[0].comparator_times_s.size, 512)
        self.assertLess(cpu[1].comparator_times_s.size, 512)
        gpu = Switching(backend="cuda").run(loops * 256, 400e-6)
        self.assertEqual(len(gpu), 512)
        for i, trace in enumerate(gpu):
            self.assertIs(trace.status, Status.OK)
            np.testing.assert_allclose(
                trace.comparator_times_s, cpu[i % 2].comparator_times_s, atol=1e-12, rtol=0
            )
            np.testing.assert_array_equal(trace.switching_levels, cpu[i % 2].switching_levels)

    def test_specialization_boundary(self):
        # Exercise both modal and matrix paths either side of the CUDA specialization limit.
        loops = [Loop.from_zpk([], [], 1, delay=1e-6), *cascade(16), *cascade(17), cascade(34)[0]]
        cpu = Switching().run(loops, 20e-6)
        gpu = Switching(backend="cuda").run(loops, 20e-6)
        for a, b in zip(cpu, gpu, strict=True):
            self.assertIs(a.status, Status.OK)
            self.assertIs(b.status, Status.OK)
            np.testing.assert_allclose(a.switching_times_s, b.switching_times_s, atol=1e-12, rtol=0)
            np.testing.assert_allclose(a.final_state.x, b.final_state.x, atol=1e-8, rtol=1e-9)

    def test_custom_kernel_state_and_failure_parity(self):
        rc = Loop.from_zpk([], [-1e5], 1e5, delay=1e-6)
        pair = Loop.from_state_space([[-1e5, 0], [1e5, -1e5]], [1e5, 0], [0, 1], delay=1e-6)
        hyst = Loop.from_state_space([[0, 0], [0, -1e5]], [1e6, 0], [1, 0], -1)
        jump = Loop.from_state_space([[-1e5, 0], [0, -1e5]], [1e5, 0], [1, 0], 0.02, delay=1e-6)
        # First delayed bridge transition coincides with an input change.
        steps = [(0, -2), (1e-7, 2), (1e-6, -2), (2e-6, 0)]
        for loop, settings, drive in (
            (jump, {}, steps),
            (hyst, {}, None),
            (pair, {"max_events": 3}, None),
            (fixture_loop(*reconstructed(NCORE)), {"max_windows": 1}, None),
            (Loop.from_zpk([], [-1e5], 1e5), {}, None),
            (rc, {}, steps),
        ):
            a = Switching(**settings).run(loop, 100e-6, drive=drive)
            b = Switching(backend="cuda", **settings).run(loop, 100e-6, drive=drive)
            self.assertEqual(a.status, b.status)
            self.assertAlmostEqual(a.duration_s, b.duration_s, delta=1e-12)
            self.assertEqual(a.final_state.bridge, b.final_state.bridge)
            np.testing.assert_allclose(a.comparator_times_s, b.comparator_times_s, rtol=0, atol=1e-12)
            np.testing.assert_allclose(a.final_state.x, b.final_state.x, rtol=0, atol=1e-8)
            np.testing.assert_allclose(a.final_state.pending_s, b.final_state.pending_s, rtol=0, atol=1e-12)

    def test_cuda_resume_with_queued_steps_and_tones(self):
        for loop in (
            circuits()[0],
            Loop.from_state_space([[-1e5, 0], [1e5, -1e5]], [1e5, 0], [0, 1], delay=1e-6),
        ):
            drive = [(0, 2), (1e-6, -2), (1.1e-6, 2), (1.2e-6, -2), (2e-6, 0)]
            tones = (Tone(1000, 0.05, 0.3),)
            cpu = Switching().run(loop, 50e-6, drive=drive, tones=tones)
            gpu = Switching(backend="cuda")
            a = gpu.run(loop, 2e-6, drive=drive, tones=tones)
            self.assertGreater(len(a.final_state.pending_s), 1)
            b = gpu.run(loop, 48e-6, initial=a.final_state)
            edges = np.r_[a.switching_times_s, 2e-6 + b.switching_times_s]
            np.testing.assert_allclose(edges, cpu.switching_times_s, atol=1e-12, rtol=0)
            np.testing.assert_allclose(b.final_state.x, cpu.final_state.x, atol=1e-8, rtol=0)

    def test_limits_restart_and_buffer_growth(self):
        loop = circuits()[0]
        solver = Switching(backend="cuda", max_events=600)
        trace = solver.run(loop, 0.002)
        self.assertIs(trace.status, Status.EVENT_LIMIT)
        self.assertEqual(trace.comparator_times_s.size, 600)
        seed = State(loop, np.zeros(1), drive=2.0, pending_s=np.array([1e-7, 2e-7]))
        first, second = solver.run([loop, loop], 5e-6, initial=[seed, None])
        np.testing.assert_array_equal(first.switching_times_s, seed.pending_s)
        self.assertGreater(second.comparator_times_s.size, 0)
