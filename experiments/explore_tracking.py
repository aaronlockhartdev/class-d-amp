"""Moving-input follow-up: uv run --locked python -m experiments.explore_tracking."""
import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product

import numpy as np

from experiments.explore_recovery import CORNERS, advance, amplifier, plant_matrices
from experiments.reference_loops import AES_FIRST, AES_SECOND, NCORE
from socd.sim import TransientStatus

MODELS = {"AES1": AES_FIRST, "AES2": AES_SECOND, "Ncore": NCORE}
GAP, HOLD, GUARD = 8e-6, 20e-6, 200e-9


def paths(plant, hz, method, tau=2e-6):
    """Last two states generate a continuous sine and cosine, not a staircase."""
    a, b, normal, backup, delay = plant
    w = 2*np.pi*hz
    matrix = np.zeros((len(a)+2,)*2)
    matrix[:-2, :-2] = a
    matrix[-2, -1], matrix[-1, -2] = w, -w
    # Either compare filtered voltage to r, or filter (voltage - r) in both paths.
    if method != "preset":
        matrix[2:-2, -2] = -a[2:, 1]

    def make(c):
        direct = 1. if method == "preset" else c[1]
        return amplifier(matrix.copy(), np.r_[b, 0., 0.], np.r_[c, -direct, 0.], delay=delay)

    active = make(normal)
    if method in ("leak", "live"):
        tau = np.inf if method == "live" else tau
        matrix[3:-2, 3:-2] -= np.eye(len(a)-3)/tau
    else:
        matrix[3:-2] = 0.
        matrix[3:-2, 3:-2] = -np.eye(len(a)-3)/tau
        if method == "preset":
            matrix[3:-2, -2] = -np.linalg.solve(a[3:, 3:], a[3:, 1])/tau
    return active, make(backup)


def start(plant):
    a, b, c, _, delay = plant
    loop = amplifier(a, b, c, delay=delay)
    fast = loop.solve(input_voltage=0.).points[-1]
    assert fast.stable and fast.frequency_hz > 200e3
    return advance(loop, fast, .4e-6, 0.)


def generator(state, level, phase):
    return replace(state, x=np.r_[state.x, level*np.sin(phase), level*np.cos(phase)])


def simulate(loop, state, dt):
    run = loop.transient(dt, initial=state, input_voltage=0.)
    if run.status != TransientStatus.OK:
        raise ArithmeticError(run.status.name)
    return run


def trigger(edges, end, gap, hold):
    """Watchdog on the bridge only. None for no transition of the protection latch."""
    gaps = np.diff(np.r_[0., edges, end])
    if not hold:
        trips = np.flatnonzero(gaps > gap)
        if trips.size:
            j = trips[0]
            return (edges[j-1] if j else 0.) + gap
    else:
        # Need a continuous train of edges, not simply elapsed time since entry.
        since = 0.
        for j, t in enumerate(edges):
            if not j or gaps[j] > gap:
                since = t
            if t-since >= hold and t+GUARD < end:
                return t+GUARD
    return None


def protect(clip, tone, idle, case, gap=GAP, hold=HOLD, first_return=False, *, bridge=None):
    """Replay to each causal latch transition. Detector observes only bridge edges."""
    level, width, amplitude, phase = case
    end = width + .00025
    state = generator(idle, level if width else amplitude, np.pi/2 if width else phase)
    start_time, backup = 0., False
    bridge = [] if bridge is None else bridge
    last_edge = bridge[-1] if bridge else 0.
    events = []
    edges = np.empty(0)
    while start_time < end:
        clipping = start_time < width
        path = (clip if clipping else tone)[backup]
        limit = width if clipping else end
        # Discard speculative events after a watchdog trip or handoff.
        run = path.transient(limit-start_time, initial=state, input_voltage=0.)
        all_edges = np.r_[edges, start_time+run.switching_times_s]
        change = trigger(all_edges-last_edge, start_time+run.duration_s-last_edge, gap, hold if backup else 0.)
        if change is not None:
            change += last_edge
            assert start_time < change <= limit
            replay = simulate(path, state, change-start_time)
            bridge.extend(start_time+replay.switching_times_s)
            state = replay.final_state
            backup = not backup
            events.append(change)
            if first_return and not backup and not clipping:
                return state
            last_edge = bridge[-1] if bridge else 0.
            edges = np.empty(0)
            start_time = change
        else:
            if run.status != TransientStatus.OK:
                raise ArithmeticError(run.status.name)
            bridge.extend(start_time+run.switching_times_s)
            state, start_time, edges = run.final_state, limit, all_edges
            if clipping:
                state = generator(replace(state, x=state.x[:-2]), amplitude, phase)
    if first_return:
        raise ArithmeticError("no handoff")
    # Verify a further millisecond under nominal control without a retrigger.
    age = end - (bridge[-1] if bridge else 0.)
    check = None if backup else simulate(tone[0], state, .001)
    if check is not None:
        bridge.extend(end+check.switching_times_s)
    widths = np.diff(bridge)
    if widths.size:
        k = widths.argmin()
        at = bridge[k+1]
        offset = at-width
        shortest = widths[k]*1e9, offset*1e6, min((abs(at-e) for e in events), default=np.inf)*1e6
    else:
        shortest = np.nan, np.nan, np.nan
    return events, check, age, shortest


def measure(plant, hz, run, age, *, n=2):
    a, b = plant[:2]
    w = 2j*np.pi*hz
    assert np.isclose(np.exp(-w*run.duration_s), 1.)
    x, y = run.initial_state, run.final_state
    assert np.allclose(x.x[-2:], y.x[-2:], atol=1e-10)
    # Include all physical states when the LC is coupled to a dynamic load.
    t = np.r_[0., run.switching_times_s, run.duration_s]
    u = np.r_[x.bridge, run.switching_levels]
    pwm = -np.diff(np.exp(-w*t)) @ u / w
    phasor = np.linalg.solve(w*np.eye(n)-a[:n, :n], b[:n]*pwm+x.x[:n]-y.x[:n])[1]
    ratio = 2*phasor/run.duration_s / (x.x[-2]-1j*x.x[-1])
    t[0] -= age
    return abs(ratio-1.), len(run.switching_times_s)/2/run.duration_s, np.diff(t).max()


def trial(args):
    plant, hz, clip, tone, idle, case, gap, hold = args
    try:
        events, run, age, shortest = protect(clip, tone, idle, case, gap, hold)
        if run is None:
            return "held", len(events), np.nan, np.nan, *shortest
        err, rate, longest = measure(plant, hz, run, age)
        status = "slow" if rate < 200e3 or longest > min(gap, GAP) else "off" if err > .05 else "ok"
        last = (events[-1]-case[1])*1e6 if events else np.nan
        return status, len(events), err, last, *shortest
    except ArithmeticError:
        return "unresolved", 0, np.nan, np.nan, np.nan, np.nan, np.nan


def margin(args):
    """First sampled kick causing another watchdog trip, without allowing retries."""
    loop, state, j, direction, coupling = args
    for pct in (0., .025, .05, .075, .1, .15, .2, .25, .35, .5, .75, 1., 1.5, 2., 3., 5., 10., 20., 50.):
        x = state.x.copy()
        x[j+3] += direction*pct/(100*coupling)
        run = loop.transient(100e-6, initial=replace(state, x=x), input_voltage=0.)
        if run.status != TransientStatus.OK:
            return "unresolved"
        if np.diff(np.r_[-GUARD, run.switching_times_s, run.duration_s]).max() > GAP:
            return pct
    return ">50"


def margins(pool, model, corner, plant, idle):
    clip = paths(plant, 0, "leak")
    for hz in (1000, 20000):
        tone = paths(plant, hz, "leak")
        for phase in np.arange(4)*np.pi/2:
            case = (1.5, 40e-6, .6, phase)
            hand = protect(clip, tone, idle, case, first_return=True)
            jobs = [(tone[0], hand, j, sign, c) for j, c in enumerate(plant[2][3:]) for sign in (-1, 1)]
            for job, lost in zip(jobs, pool.map(margin, jobs), strict=True):
                yield model, corner, hz, phase, job[2], job[3], lost


def trials(pool, model, corner, plant, idle, rng):
    methods = [("preset", 2), ("live", 2), ("clamp", 2), ("leak", 2), ("leak", 5), ("leak", 10)]
    for method, tau in methods:
        clip = paths(plant, 0, method, tau*1e-6)
        for hz in (1000, 5000, 10000, 20000):
            tone = paths(plant, hz, method, tau*1e-6)
            cases = [(v, 40e-6, .6, phase) for v, phase in product((-1.5, 1.5), np.arange(4)*np.pi/2)]
            groups = [("step", cases, clip, GAP, HOLD)]
            if (method, tau) == ("leak", 2):
                clean = [(0., 0., amp, 0.) for amp in (.6, .85)]
                burst = [(amp, .001, .6, np.pi/2) for amp in (1.1, 1.5)]
                groups.extend(("clean", clean, clip, g, HOLD) for g in (5e-6, GAP, np.inf))
                groups.extend(("burst", burst, tone, GAP, h) for h in (HOLD, 80e-6))
            for kind, cases, source, gap, hold in groups:
                jobs = [(plant, hz, source, tone, idle, case, gap, hold) for case in cases]
                for case, result in zip(cases, pool.map(trial, jobs), strict=True):
                    yield (model, corner, hz, method, tau, kind, gap*1e6, hold*1e6, *case, *result)


    # Independent damping tolerances, random overload and carrier phases.
    a, b, c, _, delay = plant
    loop = amplifier(a, b, c, delay=delay)
    jobs = []
    for _ in range(40):
        hz = int(rng.integers(1, 21))*1000
        tau = rng.uniform(1.6, 2.4, len(a)-3)*1e-6
        level = rng.choice([-1., 1.])*rng.uniform(1.02, 2.)
        case = (level, rng.uniform(8., 250.)*1e-6, rng.uniform(.1, .85), rng.uniform(0., 2*np.pi))
        state = advance(loop, idle, rng.uniform(0., 2.5e-6), 0.)
        jobs.append((plant, hz, paths(plant, 0, "leak", tau), paths(plant, hz, "leak", tau),
                     state, case, GAP, HOLD))
    for job, result in zip(jobs, pool.map(trial, jobs), strict=True):
        yield (model, corner, job[1], "leak", "1.6-2.4", "random", GAP*1e6, HOLD*1e6, *job[5], *result)


if __name__ == "__main__":
    # Two 1 us gaps don't count as a sustained train; the dropout resets the timer.
    train = np.array([1., 2., 3., 15., 21., 27., 33., 39.])*1e-6
    assert abs(trigger(train, 50e-6, GAP, HOLD) - (39e-6+GUARD)) < 1e-15
    assert abs(trigger(np.array([2., 4., 14.])*1e-6, 20e-6, GAP, 0.) - (4e-6+GAP)) < 1e-15
    rng = np.random.default_rng(629)
    kicks = "--margins" in sys.argv
    out = csv.writer(sys.stdout)
    if kicks:
        out.writerow(["model", "corner", "hz", "phase", "state", "sign", "first_trip_pct"])
    else:
        out.writerow(["model", "corner", "hz", "method", "tau_us", "case", "gap_us", "hold_us",
                      "overload", "width_s", "amplitude", "phase", "result", "changes", "error", "last_return_us",
                      "shortest_ns", "pulse_end_from_release_us", "pulse_end_nearest_change_us"])
    with ThreadPoolExecutor(max_workers=8) as pool:
        for name, params in MODELS.items():
            for key in CORNERS:
                system = plant_matrices(params, NCORE, key)
                args = pool, name, key, system, start(system)
                out.writerows(margins(*args) if kicks else trials(*args, rng))
