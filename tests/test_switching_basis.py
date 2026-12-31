"""Exercise production switching routing and diagnostics on each available device."""

import os
import unittest
from unittest.mock import patch

import numpy as np
from reference_loops import NCORE, reconstructed
from scipy.signal import tf2ss

from socd.sim import Analytic, Loop, State, Status, Switching, Tone, _basis
from socd.sim._backend import backend


def devices():
    return ("cpu", "cuda") if os.getenv("SOCD_TEST_CUDA") == "1" else ("cpu",)


def coupled():
    return Loop.from_ports(
        [[-1e5, 0], [2e5, -2e5]], [[1e5, 0], [0, 1e4]], [[0, 1], [1, 0]], [[0, -1], [0, 0]], delay=1e-6
    )


class SwitchingBasisTests(unittest.TestCase):
    def test_shared_basis_for_different_tones_and_restart(self):
        loop = coupled()
        states = [
            State(loop, np.array([0.01, -0.02]), tones=tones)
            for tones in (
                (),
                (Tone(1370, 0.03, 0.5),),
                (Tone(18000, 0.02),),
                (Tone(19000, 0.01), Tone(20000, 0.01, 0.1)),
            )
        ]
        loops = [loop] * len(states)
        for device in devices():
            engine = Switching(backend=device)
            with patch.object(_basis, "_decompose", wraps=_basis._decompose) as decompose:
                first = engine.run(loops, 0.0005, initial=states)
                decompose.assert_called_once()
            second = engine.run(loops, 0.0005, initial=[r.final_state for r in first])
            with patch.object(_basis, "_eligible", return_value=False):
                reference = engine.run(loops, 0.001, initial=states)
            for a, b, ref in zip(first, second, reference, strict=True):
                self.assertTrue(all(r.status == Status.OK and not r.matrix_retry for r in (a, b, ref)))
                np.testing.assert_allclose(
                    np.r_[a.comparator_times_s, b.comparator_times_s + 0.0005],
                    ref.comparator_times_s,
                    atol=1e-12,
                    rtol=0,
                )
                np.testing.assert_allclose(b.final_state.x, ref.final_state.x, atol=1e-8, rtol=0)
                np.testing.assert_allclose(b.sample(2e6).output, ref.sample(2e6).output[1000:], atol=1e-8)
                self.assertGreater(a.sensitivity_gain, 0)
                self.assertFalse(a.sensitive or a.numerically_uncertain)

    def test_mixed_routing_and_selective_retry(self):
        loop = coupled()
        unreachable = Loop.from_state_space(np.diag([-1e5, -2e5]), [1e5, 0], [1, 1], delay=1e-6)
        clustered = Loop.from_state_space([[-1e5, 0], [100020, -100020]], [1e5, 0], [0, 1], delay=1e-8)
        loops = [loop, unreachable, loop, clustered, loop]
        seeds = [
            State(m, np.array([0.001 * i, 0.002 * i]), tones=(Tone(1000 + i, 0.01),))
            for i, m in enumerate(loops)
        ]
        for device in devices():
            engine = Switching(backend=device)
            impl = backend(device)
            propagate = impl.trajectories
            batches = []

            def perturb(rows, t, settings, batches=batches, propagate=propagate):
                batches.append((settings.max_windows, [r.operator.ndim for r in rows]))
                results = list(propagate(rows, t, settings))
                if rows[0].operator.ndim == 1:
                    results[0] = results[0]._replace(status=Status.UNRESOLVED)
                    results[2] = results[2]._replace(uncertainty=1.0)
                return results

            with patch.object(impl, "trajectories", perturb):
                traces = engine.run(loops, 0.0005, initial=seeds)
            self.assertEqual(batches, [(64, [1, 1, 1]), (engine.max_windows, [2, 2, 2, 2])])
            self.assertEqual([t.matrix_retry for t in traces], [True, False, False, False, True])
            with patch.object(_basis, "_eligible", return_value=False):
                reference = engine.run(loops, 0.0005, initial=seeds)
            for trace, ref in zip(traces, reference, strict=True):
                self.assertEqual(trace.status, Status.OK)
                np.testing.assert_allclose(
                    trace.comparator_times_s, ref.comparator_times_s, atol=1e-12, rtol=0
                )
                np.testing.assert_allclose(trace.final_state.x, ref.final_state.x, atol=1e-8, rtol=0)

    def test_sensitive_orbit_is_not_restarted(self):
        num, den, delay = reconstructed(NCORE)
        loop = Loop.from_state_space(*tf2ss(num[::-1], den[::-1]), delay=delay)
        cycles = Analytic().solve(loop)
        for device in devices():
            engine = Switching(backend=device)
            auto = engine.run([loop] * 3, 0.000125, initial=cycles)
            with patch.object(_basis, "_eligible", return_value=False):
                matrix = engine.run([loop] * 3, 0.000125, initial=cycles)
            for traces in (auto, matrix):
                self.assertEqual([t.sensitive for t in traces], [False, True, False])
                for t in traces:
                    self.assertEqual(t.status, Status.OK)
                    self.assertFalse(t.matrix_retry or t.numerically_uncertain)

    def test_constant_drive_and_threshold_steps_match_the_matrix_form(self):
        dynamic = coupled()
        threshold = Loop.from_state_space([[-1e5, 0], [2e5, -2e5]], [1e5, 0], [0, 1], delay=1e-6)
        tones = (Tone(5000, 0.05, 0.4),)
        steps = [(0, 0.1), (1e-4, -0.2), (1.01e-4, 0.3)]
        for device in devices():
            engine = Switching(backend=device)
            for loop, drive in ((dynamic, 0.3), (threshold, 0.3), (threshold, steps)):
                for excitation in ((), tones):
                    impl = backend(device)
                    with patch.object(impl, "trajectories", wraps=impl.trajectories) as launch:
                        fast = engine.run([loop] * 2, 0.0005, drive=drive, tones=excitation)
                    self.assertEqual([r.operator.ndim for r in launch.call_args.args[0]], [1, 1])
                    with patch.object(_basis, "_eligible", return_value=False):
                        slow = engine.run([loop] * 2, 0.0005, drive=drive, tones=excitation)
                    a, b = fast[1], slow[1]
                    self.assertIs(a.status, Status.OK)
                    self.assertGreater(len(a.comparator_times_s), 20)
                    np.testing.assert_allclose(a.comparator_times_s, b.comparator_times_s, atol=1e-13, rtol=0)
                    np.testing.assert_allclose(a.final_state.x, b.final_state.x, atol=1e-9, rtol=0)
                    self.assertEqual(a.final_state.drive, b.final_state.drive)

    def test_steps_with_multiple_pending_edges_use_matrix(self):
        loop = coupled()
        drive = [(0, 2), (1e-6, -2), (1.1e-6, 2), (1.2e-6, -2), (2e-6, 0)]
        tones = (Tone(19000, 0.01), Tone(20000, 0.01))
        for device in devices():
            with patch.object(_basis, "_decompose", side_effect=AssertionError):
                trace = Switching(backend=device).run(loop, 0.0005, drive=drive, tones=tones)
            self.assertEqual(trace.status, Status.OK)
            self.assertFalse(trace.matrix_retry or trace.numerically_uncertain)
            np.testing.assert_allclose(
                trace.comparator_times_s[:3], [1e-6, 1.1e-6, 1.2e-6], atol=1e-15, rtol=0
            )
            self.assertTrue(1 < trace.sensitivity_gain < 100)

    def test_shallow_first_crossing_is_not_certified_by_unit_gain(self):
        loop = Loop.from_state_space(np.diag([-100.0, -200.0]), [100, 200], [-4, 3], delay=1e-7)
        q = 2.0**-38
        seed = State(loop, np.array([0.0, (q - 1) / 3]))
        # Comparator error = -(1-2r)^2 + q r^2, r = exp(-100t).
        exact = np.log(2 - np.sqrt(q)) / 100
        for device in devices():
            t = Switching(backend=device).run(loop, np.log(2) / 100, initial=seed)
            self.assertEqual(t.status, Status.OK)
            self.assertTrue(t.matrix_retry and t.numerically_uncertain)
            self.assertEqual(t.sensitivity_gain, 1.0)
            self.assertFalse(t.sensitive)
            self.assertGreater(t.timing_uncertainty_s, 1e-12)
            self.assertAlmostEqual(t.comparator_times_s[0], exact, delta=t.timing_uncertainty_s)

    def test_native_modal_retry_restores_complex_state(self):
        loop = Loop.from_zpk([], [-2e5 + 1e5j, -2e5 - 1e5j], 5e10, delay=1e-6)
        tones = (Tone(1400, 0.01, 0.3),)
        for device in devices():
            engine = Switching(backend=device)
            ref = engine.run(loop, 0.0002, tones=tones)
            impl = backend(device)
            propagate = impl.trajectories

            def fail_modal(rows, t, settings, propagate=propagate):
                for result in propagate(rows, t, settings):
                    yield result._replace(status=Status.UNRESOLVED) if rows[0].operator.ndim == 1 else result

            with patch.object(impl, "trajectories", fail_modal):
                retry = engine.run(loop, 0.0002, tones=tones)
            self.assertTrue(retry.matrix_retry)
            self.assertEqual(retry.status, Status.OK)
            np.testing.assert_allclose(retry.comparator_times_s, ref.comparator_times_s, atol=1e-12, rtol=0)
            np.testing.assert_allclose(retry.final_state.x, ref.final_state.x, atol=1e-8, rtol=0)
            self.assertEqual(engine.run(loop, 0.0002, initial=retry.final_state).status, Status.OK)
