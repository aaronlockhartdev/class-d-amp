"""Fixed fallback experiment. Run with uv run --locked python -m experiments.explore_recovery."""
import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product, repeat

import numpy as np
from numpy.polynomial import Polynomial
from scipy.signal import place_poles, tf2ss

from experiments.reference_loops import AES_FIRST, AES_SECOND, NCORE, reconstructed
from socd.sim import Amplifier, TransientStatus

# Relative L, C, load and delay. Assume 4 ohms at the fitted LC operating point.
CORNERS = {
    "base": (1., 1., 1., 1.),
    "2ohm": (1., 1., .5, 1.),
    "8ohm": (1., 1., 2., 1.),
    "slow": (1.1, 1.05, .75, 1.05),
    "fast": (.9, .95, 2., .95),
}


def plant_matrices(params, plant, corner):
    """Parallel feedback from one LC, with one comparator and one transport queue."""
    fp, qp, _, _, fz, qz, zero, pole, _, *extra = params
    fl, ql, delay = plant[2], plant[3], plant[8]
    lm, cm, rm, dm = CORNERS[corner]
    w = 2*np.pi*fl*1e3
    inductance, capacitance, load = lm*4/(w*ql), cm*ql/(4*w), rm*4

    # Use normalized time for the nominal filter's companion coordinates.
    s = Polynomial([0., 50.])
    rate = 2*np.pi*50e3
    num = (1 + s/(fz*qz) + (s/fz)**2) * (1 + s/zero)
    den = (1 + s/(fp*qp) + (s/fp)**2) * (1 + s/pole)
    for f in extra:
        den *= 1 + s/f
    a, b, c, d = tf2ss(num.coef[::-1], den.coef[::-1])

    # Philips lead-lag from philips_ucd(), normalized to unity DC.
    tau_z = (4700 + 910)*560e-12
    tau_p = (tau_z + (4700/220)*910*560e-12)/(1 + 4700/220)
    gain = tau_z/tau_p
    # [inductor current, capacitor voltage, fallback lag state, nominal states...]
    A = np.zeros((len(a) + 3, len(a) + 3))
    A[:3, :3] = [[0., -1/inductance, 0.], [1/capacitance, -1/(load*capacitance), 0.],
                 [0., 1/tau_p, -1/tau_p]]
    A[3:, 3:], A[3:, 1] = rate*a, rate*b[:, 0]
    B = np.zeros(len(A))
    B[0] = 1/inductance
    nominal, fallback = np.zeros_like(B), np.zeros_like(B)
    nominal[1], nominal[3:] = d.item(), c[0]
    fallback[1:3] = gain, 1 - gain
    return A, B, nominal, fallback, delay*dm*1e-9


def amplifier(a, b, c, delay):
    # Comparator injection, with the capacitor voltage as measurement.
    return Amplifier(a, np.c_[b, np.zeros_like(b)], np.stack([c, np.eye(len(c))[1]]),
                     [[0, -1], [0, 0]], delay)


def controllers(params, plant=NCORE, corner="base"):
    A, B, nominal, fallback, delay = plant_matrices(params, plant, corner)
    a, b, c = A[3:, 3:], A[3:, 1], nominal[None, 3:]
    rate = 2*np.pi*50e3

    def loop(matrix, output):
        return amplifier(matrix, B, output, delay)

    # During tracking only, inject K(y_fallback - y_nominal) into the inactive
    # nominal states. Same pole-placement recipe, different K per controller.
    tracking = A.copy()
    k = place_poles(a.T/rate, c.T, -np.geomspace(.8, 4., len(a))).gain_matrix[0]
    tracking[3:] += np.outer(rate*k, fallback - nominal)
    blend = [loop(A, (1-r)*fallback + r*nominal) for r in np.arange(8)/8]
    # Steady state of the nominal controller per volt at its input.
    dc = -np.linalg.solve(a, b)
    return loop(A, nominal), blend[0], loop(tracking, fallback), blend, dc


def advance(loop, state, duration, voltage):
    trace = loop.transient(duration, initial=state, input_voltage=voltage)
    if trace.status != TransientStatus.OK:
        raise ArithmeticError(trace.status.name)
    return trace.final_state


def trial(paths, idle, modes, case):
    """Observe 1 ms after release, including the fallback hold. No early exit."""
    normal, fallback, tracking, blend, dc = paths
    phase, level, width_us = case
    voltage = modes.input_voltage
    start = advance(normal, idle, phase/idle.frequency_hz, 0.)
    detected = advance(normal, start, 5e-6, level)
    remaining = (width_us - 5)*1e-6
    results = []

    def finish(method, state, hold=0., z=None, last_edge=None):
        if z is not None:
            # Never reset LC, the fallback state, bridge level or delay queue.
            state = replace(state, x=np.r_[state.x[:3], z])
        run = normal.transient(.001-hold, initial=state, input_voltage=voltage)
        outcome = modes.classify(run, target_frequency_hz=modes.points[-1].frequency_hz).outcome
        # When available include the pulse spanning the final handoff.
        edges = run.switching_times_s
        if last_edge is not None:
            edges = np.r_[last_edge - hold, edges]
        pulse = np.min(np.diff(edges)) if len(edges) > 1 else np.nan
        results.append((*case, voltage, method, hold*1e6, outcome.name, pulse*1e9, pulse < normal.loop.delay))

    clipped = advance(normal, detected, remaining, level)
    finish("none", clipped)
    zero = np.zeros_like(dc)
    if voltage:
        finish("preset_only", clipped, z=dc*voltage)
    else:
        finish("reset_only", clipped, z=zero)
        state = advance(tracking, detected, remaining, level)
        finish("tracking", advance(tracking, state, 20e-6, voltage), 20e-6)

    clipped = advance(fallback, detected, remaining, level)
    if not voltage:
        state = clipped
        for stage in blend:
            state = advance(stage, state, 20e-6/len(blend), voltage)
        finish("blend", state, 20e-6)
        state = advance(fallback, clipped, 5e-6, voltage)
        finish("reset_5", state, 5e-6, zero)
    release = fallback.transient(20e-6, initial=clipped, input_voltage=voltage)
    assert release.status == TransientStatus.OK
    last = release.switching_times_s[-1] if release.switching_times_s.size else None
    finish("direct", release.final_state, 20e-6, last_edge=last)
    finish("reset_20", release.final_state, 20e-6, zero, last)

    # Deliberately give the switch a phase reference: first bridge transition
    # after 20 us, then 200 ns guard. Replay exactly up to that point.
    probe = fallback.transient(30e-6, initial=clipped, input_voltage=voltage)
    edges = probe.switching_times_s[probe.switching_times_s >= 20e-6]
    if probe.status != TransientStatus.OK or not len(edges):
        raise ArithmeticError("no fallback edge in the handoff window")
    hold = edges[0] + 200e-9
    state = advance(fallback, clipped, hold, voltage)
    last = edges[edges <= hold][-1]
    finish("sync_reset", state, hold, zero, last)
    if voltage:
        finish("sync_preset", state, hold, dc*voltage, last)

    # The inactive controller cannot affect the fallback trajectory. Integrate
    # its independent relaxation analytically: toward zero during overload,
    # then toward the DC preset for the returning input.
    for tau, gain, label in [(2e-6, 1., "charge_2"), (5e-6, 1., "charge_5"), (2e-6, .98, "charge_low")]:
        if not voltage and gain != 1.:
            continue
        before = detected.x[3:]*np.exp(-remaining/tau)
        desired = dc*voltage*gain
        z = desired + (before - desired)*np.exp(-hold/tau)
        finish(label, state, hold, z, last)
    return results


def study():
    # A separate negative return level with different pulse widths and phases.
    rng = np.random.default_rng(180)
    extra = list(zip(rng.random(16), rng.choice([-1., 1.], 16)*rng.uniform(1., 2., 16),
                     rng.uniform(8., 200., 16), strict=True))
    with ThreadPoolExecutor(max_workers=8) as pool:
        for name, params in [("AES1", AES_FIRST), ("AES2", AES_SECOND), ("Ncore", NCORE)]:
            plants = [("shared", NCORE, key) for key in CORNERS]
            if params != NCORE:
                plants.append(("original", params, "base"))
            for plant_name, plant, corner in plants:
                paths = controllers(params, plant, corner)
                normal, fallback = paths[:2]
                if params == plant and corner == "base":
                    num, den, _ = reconstructed(params)
                    # The hidden fallback lag contributes a cancelling pole and zero.
                    z = 2j*np.pi*np.geomspace(10., 1e7, 100)
                    actual = normal.loop.response(z.imag/(2*np.pi))*np.exp(z*normal.loop.delay)
                    np.testing.assert_allclose(actual, Polynomial(num)(z)/Polynomial(den)(z), rtol=1e-7)
                safe, = fallback.loop.solve().branches
                assert safe.stable.item() and safe.frequency_hz.item() > 200e3
                rest = normal.solve(input_voltage=0.)
                for voltage in ([0.] if plant_name == "original" else [0., .4, .7, -.6]):
                    modes = normal.solve(input_voltage=voltage) if voltage else rest
                    assert modes.points[-1].stable and modes.points[-1].frequency_hz > 200e3 and not modes.unresolved
                    phases = [.05, .3] if voltage else [.05, .3, .55, .8]
                    cases = list(product(phases, [-2., -1.05, 1.05, 2.], [20, 500]))
                    if voltage < 0:
                        cases = extra
                    for rows in pool.map(trial, repeat(paths), repeat(rest.points[-1]), repeat(modes), cases):
                        for row in rows:
                            yield (name, plant_name, corner, *row)


if __name__ == "__main__":
    out = csv.writer(sys.stdout)
    out.writerow(["controller", "plant", "corner", "phase", "level", "width_us", "return",
                  "method", "hold_us", "outcome", "min_pulse_ns", "sub_delay"])
    out.writerows(study())
