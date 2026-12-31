"""Set SOCD_TEST_CUDA=1 for parity tests on an NVIDIA GPU."""

import os
import unittest

import numpy as np
from reference_loops import NCORE, fixture_loop, reconstructed

from socd.sim import Analytic, Loop, State, Status, Switching, Tone


def circuits():
    return [
        Loop.from_zpk([], [-1e5], 1e5, delay=1e-6),
        Loop.from_ports([[-1e5]], [[1e5, 0]], [[1], [1]], [[0, -1], [0, 0]], delay=1e-6),
        fixture_loop(*reconstructed(NCORE)),
        Loop([[0]], [1e6], [1], -1),
        Loop.from_zpk([], [-2e5], 2e5, delay=1.1e-6),
    ]


class BatchTests(unittest.TestCase):
    def test_cpu_batch_shape_seeds_and_order(self):
        loops = circuits()
        sweeps = Analytic().batch(loops, [0.3, 0.5])
        seeds = [sweep[1][-1] for sweep in sweeps]
        traces = Switching().batch(loops, 40e-6, initial=seeds)
        for loop, sweep, seed, trace in zip(loops, sweeps, seeds, traces, strict=True):
            self.assertEqual(len(sweep), 2)
            self.assertIs(seed.state.loop, loop)
            self.assertIs(trace.status, Status.OK)
            np.testing.assert_allclose(trace.frequency_hz, seed.frequency_hz)
        with self.assertRaises(ValueError):
            Switching().batch(loops, 0.001, initial=seeds[:-1])

    def test_no_implicit_fallback(self):
        loop = circuits()[0]
        for name in ["auto", "unknown"]:
            with self.assertRaises(ValueError):
                Analytic(backend=name).solve(loop)
            with self.assertRaises(ValueError):
                Switching(backend=name).run(loop, 0.001)


@unittest.skipUnless(os.getenv("SOCD_TEST_CUDA") == "1", "requires CUDA hardware")
class CudaTests(unittest.TestCase):
    def test_analytic_parity(self):
        loops = circuits()
        duties = [0.3, 0.5, 0.7]
        cpu = Analytic(frequency_points=48).batch(loops, duties)
        gpu = Analytic(backend="cuda", frequency_points=48).batch(loops, duties)
        for a, b in zip(cpu, gpu, strict=True):
            for left, right in zip(a, b, strict=True):
                for p, q in zip(left, right, strict=True):
                    np.testing.assert_allclose(p.frequency_hz, q.frequency_hz, rtol=1e-9)
                    np.testing.assert_allclose(p.dc_gain, q.dc_gain, rtol=1e-7)
                    self.assertEqual(p.stable, q.stable)
                    self.assertEqual(p.state is None, q.state is None)
        with self.assertRaises(NotImplementedError):
            Analytic(backend="cuda").solve(Loop([[0, 1], [0, 0]], [0, 1], [1, 0]))

    def test_cuda_grid_boundaries_and_hidden_modes(self):
        integrator = Loop([[0]], [1e6], [1], -1)
        for band in ((250e3, 400e3), (1e5, 250e3)):
            (point,) = Analytic(backend="cuda", frequency_range_hz=band).solve(integrator)
            self.assertAlmostEqual(point.frequency_hz, 250e3)
        hidden = Loop(np.diag([-1e5, 1e6]), [1e5, 0], [1, 0], delay=1e-6)
        (point,) = Analytic(backend="cuda").solve(hidden)
        self.assertFalse(point.stable)
        self.assertAlmostEqual(point.frequency_hz, 261913.352888, places=5)

    def test_event_parity(self):
        loops = circuits()
        tones = (Tone(1000, 0.08), Tone(3000, 0.05, 0.2))
        for args in ({}, {"drive": [(0, 0.1), (14e-6, -0.1)], "tones": tones}):
            cpu = Switching().batch(loops, 40e-6, **args)
            gpu = Switching(backend="cuda").batch(loops, 40e-6, **args)
            for a, b in zip(cpu, gpu, strict=True):
                self.assertIs(a.status, Status.OK)
                self.assertIs(b.status, Status.OK)
                np.testing.assert_allclose(a.comparator_times_s, b.comparator_times_s, atol=1e-12, rtol=0)
                np.testing.assert_allclose(a.final_state.x, b.final_state.x, atol=1e-8)
                np.testing.assert_allclose(a.sample(2e6).feedback, b.sample(2e6).feedback, atol=1e-8)

    def test_limits_restart_and_buffer_growth(self):
        loop = circuits()[0]
        solver = Switching(backend="cuda", max_events=600)
        trace = solver.run(loop, 0.002)
        self.assertIs(trace.status, Status.EVENT_LIMIT)
        self.assertEqual(trace.comparator_times_s.size, 600)
        seed = State(loop, np.zeros(1), drive=2.0, pending_s=np.array([1e-7, 2e-7]))
        first, second = solver.batch([loop, loop], 5e-6, initial=[seed, None])
        np.testing.assert_array_equal(first.switching_times_s, seed.pending_s)
        self.assertGreater(second.comparator_times_s.size, 0)
