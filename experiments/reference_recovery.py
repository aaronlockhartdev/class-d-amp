"""Compare matched cascade and additive protection on fitted loops and frozen search picks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from socd._files import run_directory
from socd.opt import (
    Architecture,
    ComplexPolePair,
    ComplexZeroPair,
    Controller,
    Plant,
    RealPole,
    RealZero,
)
from socd.opt.benchmark import _csv
from socd.sim import TransientStatus

from .clip_release import carrier_at_deadline
from .decomposition import FINAL, OPTIONS, circuits, handover, winners
from .input_synthesis import Input
from .reference_loops import AES_FIRST, AES_SECOND, NCORE, fixture_loop, reconstructed
from .speakers import holdout

FITS = {'Ncore': NCORE, 'AES1': AES_FIRST, 'AES2': AES_SECOND}


def reference(params, factor=1.):
    fp, qp, fl, ql, fz, qz, zero, pole, delay, *extra = params
    w = 2*np.pi*fl*1000
    plant = Plant(4., 4/(w*ql), ql/(4*w), delay*factor*1e-9)
    model = Architecture.from_paths(Controller(
        poles=[ComplexPolePair(fp*1000, qp), RealPole(pole*1000), *(RealPole(f*1000) for f in extra)],
        zeros=[ComplexZeroPair(fz*1000, qz), RealZero(zero*1000)], reference='comparator'))
    # Keep the LC and all real poles. Remove the active complex pair and its zero pair.
    split = ('cascade', 6 if extra else 2, 2, 'off')
    return plant, model, split


def matched(plant, model, x, split):
    cascade, reduced, off = circuits(plant, model, x, split, capacitor=True)
    _, poles, _, current = split
    parallel, _, isolated = circuits(plant, model, x, ('parallel', poles, -1, current), capacitor=True)
    # Both decompositions retain the same physical and modal states. Only the readout
    # and the disconnected states' input change. Use the same reduced readout for both.
    n = len(reduced._systems[0].a)
    def retained(amp):
        m, = amp._systems
        a = m.a*m.scale[:, None]/m.scale
        assert not a[:n, n:].any()
        return np.c_[a[:n, :n], (m.b*m.scale)[:n], (m.input_b*m.scale)[:n]]

    for amp in (cascade, parallel):
        np.testing.assert_allclose(retained(amp), retained(reduced))
    return {'cascade': (cascade, reduced, off), 'additive': (parallel, reduced, isolated)}


def detector(wave, reduced):
    # Experimental thresholds, not published settings. Decisions use only samples so far.
    error = abs(wave.input_voltage-wave.output)
    count = 10 if reduced else 4
    inside = error < .05 if reduced else error > .9
    if len(error) >= count:
        ready = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(inside, count).all(axis=1))
        if ready.size:
            return wave.time_s[ready[0]+count-1]
    return None


def automatic(pair, level):
    """Replay to each switch. Keep the bridge queue and let isolated states decay naturally."""
    normal, reduced, off = pair
    steps = [(0., 0.), (.0005, level), (.001, 0.)]
    state, t, changes, stored = 'rest', 0., [], None
    while len(changes) < 10:
        isolated = stored is not None
        path = reduced if isolated else normal
        drive = [(0., next(v for at, v in reversed(steps) if at <= t))]
        drive.extend((at-t, v) for at, v in steps if at > t)
        run = path.transient(.002-t, initial=state, input_voltage=drive)
        assert run.status == TransientStatus.OK
        dt = detector(run.sample(2e6), isolated)
        if dt is None:
            return changes, None if isolated else run
        replay = path.transient(dt, initial=state, input_voltage=[p for p in drive if p[0] <= dt])
        assert replay.status == TransientStatus.OK
        state = replay.final_state
        if isolated:
            state = replace(state, x=np.r_[state.x, expm(off*dt) @ stored])
            stored = None
        else:
            stored = state.x[-len(off):]
            state = replace(state, x=state.x[:-len(off)])
        t += dt
        changes.append(t)
    return changes, None


def benchmark(task):
    name, factor = task
    params = FITS[name]
    plant, model, split = reference(params, factor)
    num, den, delay = reconstructed(params)
    expected = fixture_loop(num, den, delay*factor)
    freq = np.geomspace(20., 4e6, 128)
    rows = []
    for kind, pair in matched(plant, model, np.empty(0), split).items():
        normal, reduced, off = pair
        np.testing.assert_allclose(normal.loop.response(freq), expected.response(freq), rtol=1e-6, atol=1e-12)
        points = normal.solve(0., options=OPTIONS)
        target = max(points.points, key=lambda p: p.frequency_hz)
        assert target.stable
        for level in ((-2., 2., -1.1, 1.1, -.4, .4, -.01, .01) if name == 'Ncore' else (-2., 2.)):
            base = {'design': name, 'delay_factor': factor, 'kind': kind, 'level': level}
            for hold in ((None, 0, 5, 20) if abs(level) == 2 else (None,)):
                if hold is None:
                    run = normal.transient(.002, input_voltage=[(0., 0.), (.0005, level), (.001, 0.)])
                else:
                    state, h, _ = handover(normal, reduced, off, 'rest', 0., hold, 'natural', level)
                    run = normal.transient(.001-h, initial=state, input_voltage=0.)
                assert run.status == TransientStatus.OK
                end = points.classify(run, target_frequency_hz=target.frequency_hz)
                rows.append(dict(base, policy='full' if hold is None else str(hold), outcome=end.outcome.name,
                                 changes=0 if hold is None else 2, entry_us=None, exit_us=None))
            if name == 'Ncore':
                changes, run = automatic(pair, level)
                if run is None:
                    outcome = 'SWITCH_LIMIT' if len(changes) == 10 else 'HELD'
                else:
                    outcome = points.classify(run, target_frequency_hz=target.frequency_hz).outcome.name
                rows.append(dict(base, policy='auto', outcome=outcome, changes=len(changes),
                                 entry_us=(changes[0]-.0005)*1e6 if changes else None,
                                 exit_us=(changes[-1]-.001)*1e6 if run and changes else None))
    return rows


def challenge(task):
    family, x, i, plant = task
    model = Input(family, (1., 0.)).model
    rows = []
    for kind, (normal, reduced, off) in matched(plant, model, x, FINAL[family]).items():
        targets = {v: max(normal.solve(v, options=OPTIONS).points, key=lambda p: p.frequency_hz)
                   for v in (0., -.75, .75)}
        assert all(p.stable and p.frequency_hz > 200e3 for p in targets.values())
        for voltage, target in targets.items():
            for level in (-2., 2.):
                for hold in (20, 200, 400):
                    switch = handover(normal, reduced, off, targets[0.], voltage, hold, 'sync_bleed', level)
                    row = {'design': family, 'plant': i, 'kind': kind, 'level': level, 'voltage': voltage,
                           'hold_us': hold, 'no_edge': switch is None, 'carrier': False, 'short': False}
                    rows.append(row)
                    if switch is None:
                        continue
                    restart, h, prior = switch
                    trace = normal.transient(.002-h, initial=restart, input_voltage=voltage)
                    assert trace.status == TransientStatus.OK
                    edges = np.r_[prior, trace.switching_times_s+h]
                    row.update(carrier=carrier_at_deadline(trace, target.frequency_hz, h),
                               short=np.any(np.diff(edges)[edges[1:] >= -.000495] < plant.delay_s))
    return rows


def summaries(references, challenges):
    groups = {}
    for r in references:
        key = r['design'], r['kind'], abs(r['level']), r['policy'], r['outcome'], r['changes']
        groups[key] = groups.get(key, 0) + 1
    fields = ('design', 'kind', 'amplitude', 'policy', 'outcome', 'changes')
    fits = [dict(zip(fields, key, strict=True), cases=n) for key, n in groups.items()]
    groups = {}
    for r in challenges:
        key = r['design'], r['kind'], r['hold_us']
        groups.setdefault(key, []).append(r)
    designs = []
    for (design, kind, hold), cases in groups.items():
        row = {'design': design, 'kind': kind, 'hold_us': hold, 'cases': len(cases),
               'no_edge': sum(r['no_edge'] for r in cases), 'short': sum(r['short'] for r in cases)}
        for name, sign in [('zero', 0), ('same', 1), ('reversal', -1)]:
            row[name] = sum(r['carrier'] for r in cases if np.sign(r['voltage']*r['level']) == sign)
        designs.append(row)
    return fits, designs


def run(root, workers):
    picks = winners()
    run_directory(root, 'reference-recovery', {'fits': FITS, 'seed': 1445,
                                               'designs': {f: x.tolist() for f, x in picks.items()}})
    with ProcessPoolExecutor(workers, mp_context=get_context('spawn')) as pool:
        jobs = [(name, factor) for name in FITS for factor in np.linspace(.99, 1.01, 16)]
        reference_rows = [r for batch in pool.map(benchmark, jobs) for r in batch]
        _csv(root/'references.csv', reference_rows)
        plants = tuple(holdout((4., 8.), seed=1445))
        tasks = [(f, x, i, p) for f, x in picks.items() for i, p in enumerate(plants) if p.speaker]
        rows = [r for batch in pool.map(challenge, tasks) for r in batch]
        _csv(root/'challenge.csv', rows)
    fits, designs = summaries(reference_rows, rows)
    _csv(root/'reference-recovery.csv', fits)
    _csv(root/'matched-splits.csv', designs)
    print(f'Saved {root}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    run(args.out, args.workers)
