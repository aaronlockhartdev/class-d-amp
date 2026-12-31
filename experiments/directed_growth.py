"""Paired, performance-directed experiment: append a channel or retune the parent."""
import argparse
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np

from socd.sim import Amplifier, TransientStatus

from .conditioning import multi_delay
from .generation import evaluate, run
from .generation_check import GRID, OPTIONS
from .growth import BATCH, FORMS, build_system, construct

SEEDS = range(1301, 1349)
TIMEOUT = 300e-6


def circuit(topo, u, delay, load, switch=-1):
    a, b, c = (x[0] for x in build_system(topo, u[None], load, switch))
    amp = Amplifier(a, np.column_stack((b, 0*b)), c, [[0, -1], [0, 0]], delay)
    return amp, -c[0] @ np.linalg.solve(a, b)


def clip_state(amp, idle, shunt, level, hold, phase=.25):
    # A reference-window detector connects the shunt during the over-range step.
    # Both models use the same physical state coordinates, including capacitor voltages.
    # Start between edges: reversing exactly at a decision creates coincident toggles.
    start = amp.transient(phase/idle.branches[0].refined_frequency_hz.item(),
                          initial=idle._tone_states[0][0])
    if start.status != TransientStatus.OK:
        raise ArithmeticError('initial phase')
    # Bound the matrix solver's per-segment work on long, stiff rail holds.
    steps = [(t, level) for t in np.linspace(0, hold, 17)[:-1]]
    clipped = shunt.transient(hold, input_voltage=steps, initial=start.final_state)
    if clipped.status != TransientStatus.OK:
        raise ArithmeticError('clip transition')
    rail = clipped.final_state.bridge == np.sign(level) and (
        not len(clipped.switching_times_s) or clipped.switching_times_s[-1] < hold-5e-6)
    return clipped.final_state, bool(rail)


def release(amp, idle, shunt, level, hold):
    state, rail = clip_state(amp, idle, shunt, level, hold)
    recovery = amp.recovery(idle.branches[0], [0.], duration=TIMEOUT,
                            initial=state, rtol=1e-3)
    if recovery.status[0] != TransientStatus.OK:
        raise ArithmeticError('release transition')
    return recovery.confirmation_s[0]*1e6, rail


def tone(idle, frequency, amplitude):
    result = idle.distortion(frequency, amplitude/abs(idle.response(frequency)))
    if abs(result.amplitudes[0]/amplitude-1) > .02 or not np.isfinite(result.thd_db):
        raise ArithmeticError('tracking')
    return result.thd_db


def measure(topo, u, delay, switch, validate=False):
    amp, rail = circuit(topo, u, delay, 4.)
    result = {'status': 'ok', 'thd': None, 'us': None, 'rails': 0, 'cases': 0,
              'recovered': 0, 'bare_us': None, 'bare_recovered': 0}
    times, bare, tones = [], [], []
    try:
        for load in ((4., 8., np.inf) if validate else (4.,)):
            if load != 4.:
                amp, _ = circuit(topo, u, delay, load)
            shunt, _ = circuit(topo, u, delay, load, switch)
            if validate:
                for model in (amp, shunt):
                    branches = model.loop.solve(GRID, options=OPTIONS).branches
                    stable = [b for b in branches if b.duties[-1] == .5 and b.stable[-1]]
                    if len(stable) != 1 or not np.array_equal(stable[0].duties, GRID) or not (
                            stable[0].stable.all() and 400e3 <= stable[0].refined_frequency_hz[-1] <= 650e3):
                        raise ArithmeticError('branch')
            idle = amp.at_idle(target_frequency_hz=575e3, options=OPTIONS)
            if not validate:
                tones.append(tone(idle, 1e3, .5))
            elif np.isfinite(load):
                tones.append(tone(idle, 6e3, .75))
            for sign in (-1, 1):
                hold = 160e-6 if validate else 80e-6
                level = sign*rail*(1.5 if validate else 1.35)
                t, saturated = release(amp, idle, shunt, level, hold)
                times.append(t)
                result['rails'] += int(saturated)
                if validate:
                    bare.append(release(amp, idle, amp, level, hold)[0])
    except (ValueError, ArithmeticError) as error:
        result['status'] = str(error)
        return result
    result.update(thd=max(tones), us=max(times) if np.isfinite(times).all() else None,
                  cases=len(times), recovered=int(np.isfinite(times).sum()),
                  bare_recovered=int(np.isfinite(bare).sum()),
                  bare_us=max(bare) if bare and np.isfinite(bare).all() else None)
    return result


def batch(topo, u, switch):
    def build(load, keep, mode=-1):
        return build_system(topo, u[keep], load, mode)

    delay = multi_delay(build)
    _, _, worst, ok, _ = evaluate(build, 0, u[:, 0], delay)
    both = partial(build, mode=switch)
    _, _, other, protected, _ = evaluate(both, 0, u[:, 0], np.where(ok, delay, np.nan))
    indices = np.flatnonzero(ok & protected)
    order = np.argsort(np.maximum(worst, other)[indices])
    return len(indices), [(topo, u[j], delay[j], switch) for j in indices[order[:2]]]


def choose(seed, arm, proposals):
    start = perf_counter()
    count = passed = measured = eligible = 0
    score, winner, metrics = np.inf, None, None
    for topo, u, switch in proposals:
        count += len(u)
        n, candidates = batch(topo, u, switch)
        passed += n
        for candidate in candidates:
            measured += 1
            result = measure(*candidate)
            if result['us'] is None:
                continue
            eligible += 1
            # Trade 10 us of worst recovery for 1 dB of THD on the training tests.
            value = result['thd']+.1*result['us']
            if value < score:
                score, winner, metrics = value, candidate, result
    row = {'seed': seed, 'arm': arm, 'attempts': count, 'passed': passed, 'measured': measured,
           'eligible': eligible, 'seconds': round(perf_counter()-start, 5), 'graph': None,
           'stages': None, 'switch': None, 'delay_s': None, 'coordinates': None,
           'train_thd': None, 'train_us': None, 'status': 'no winner', 'thd': None, 'us': None,
           'rails': 0, 'cases': 0, 'recovered': 0, 'bare_us': None, 'bare_recovered': 0}
    if winner is not None:
        (graph, stages), x, delay, switch = winner
        row.update(graph=graph, stages=''.join(f for f, _ in stages), switch=switch,
                   delay_s=delay, coordinates=' '.join(map(str, x)),
                   train_thd=metrics['thd'], train_us=metrics['us'])
        row.update(measure(*winner, validate=True))
    return row, winner


def experiment(seed):
    rng = np.random.default_rng(seed)
    parent, winner = choose(seed, 'parent', ((construct(rng), rng.random((BATCH, 14)), 0) for _ in range(6)))
    rows = [parent]
    if winner is None:
        return rows
    (idx, stages), x, _, _ = winner
    # Same topology schedule and new component draws for the cold and inherited children.
    draws = rng.random((6, BATCH, 14))
    local = draws.copy()
    local[:, :, :8] = np.clip(x[:8]+rng.normal(0, .08, (6, BATCH, 8)), 0, 1)
    for arm in ('cold', 'inherit', 'retune'):
        proposals = []
        for j, f in enumerate(FORMS*2):
            t = stages if arm == 'retune' else stages+((f, 0),)
            proposals.append(((idx, t), draws[j] if arm == 'cold' else local[j], 0 if arm == 'retune' else j//3))
        rows.append(choose(seed, arm, proposals)[0])
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--out', type=Path, default=Path('runs/directed-growth.csv'))
    args = parser.parse_args()
    import multiprocessing
    multiprocessing.set_start_method('spawn')
    run(experiment, SEEDS, args.out, args.workers)
