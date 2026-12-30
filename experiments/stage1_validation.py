"""Independent CPU checks on frozen Stage 1 picks, one checkpoint per completed search."""
import argparse
import json
from concurrent.futures import as_completed
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from socd.opt.benchmark import _csv
from socd.opt.verify import distortion
from socd.sim import Amplifier

from . import joint_filter as joint
from . import stage1
from .pilot_validation import OPTIONS, read

PANEL = 1493
RATED = replace(stage1.TESTS, thd=tuple((f, joint.PEAK) for f in joint.PROFILE_HZ), imd_levels=(joint.PEAK/2,))
FAILURES = (ValueError, ArithmeticError, np.linalg.LinAlgError)


def panel():
    train = joint.envelope()[0] + stage1.EXTRA
    unseen = tuple(joint.holdout((4., 8.), seed=PANEL))
    stress = replace(train[2], delay_s=157.5e-9)
    return train, tuple(p for p in unseen if p.speaker), (*[p for p in unseen if p.parallel_rc], stress)


def design(row):
    x = np.asarray(json.loads(row['coordinates']))
    model = stage1.model(int(row['order']), row['family'])
    components = tuple(float(row[k]) for k in ('l_h', 'c_f', 'delay_s'))
    return model, x, components


def matrices(amp):
    """Restore the physical state units (first two states: inductor A, capacitor V)."""
    m, = amp._systems
    scale = m.scale
    a = m.a * scale[:, None] / scale
    b = np.column_stack((m.b, m.input_b)) * scale[:, None]
    return a, b, m.c / scale, np.array([m.d, m.input_d])


def terminal(amp, delay):
    a, b, c, d = matrices(amp)
    voltage = np.zeros_like(c)
    voltage[1] = 1.
    return Amplifier(a, b, [c, voltage], [d, [0., 0.]], delay)


def measure(amp, plant):
    bench = amp.at_idle(target_frequency_hz=joint.BAND.target_frequency_hz, options=OPTIONS)
    out = replace(bench, amp=terminal(amp, plant.delay_s))  # Same feedback orbit, different observation port.
    values = {'idle_hz': bench.branches[0].refined_frequency_hz.item()}
    for name, tests in (('standard', joint.DEFAULT_TESTS), ('rated', RATED)):
        result = distortion(bench, tests, speaker=plant.speaker is not None)
        if result['status'] != 'ok':
            raise ArithmeticError(f"{name}: {result['status']}")
        for metric in ('thd_db', 'imd_db'):
            values[f'{name}_{metric}'] = result[metric]
    peaks = [joint.sustained(out, hz, joint.PEAK) for hz in joint.TONES + joint.PROFILE_HZ]
    if not all(ok and np.isfinite(db) for ok, db in peaks):
        raise ArithmeticError('sustained tracking')
    return dict(values, peak_db=max(db for _, db in peaks))


def validate(row):
    model, x, components = design(row)
    train, drivers, stress = panel()
    spec = joint.problem(row['family'], train, joint.PEAK, model=model)
    cases = []
    # Fixed switching subset: both nominal resistors and the first fresh driver of each rating.
    for group, plants in (('train', train), ('driver', drivers), ('stress', stress)):
        for i, p in enumerate(plants):
            plant = joint.retune(p, *components)
            switching = (group == 'train' and i in (0, 4)) or (group == 'driver' and i in (0, 12))
            case = {'group': group, 'index': i, 'load': p.load_ohm, 'screen': False,
                    'switching': switching, 'error': '', 'radius': np.nan, 'idle_hz': np.nan,
                    'standard_thd_db': np.nan, 'standard_imd_db': np.nan,
                    'rated_thd_db': np.nan, 'rated_imd_db': np.nan, 'peak_db': np.nan}
            cases.append(case)
            try:
                # Open circuits need a loaded first row in Problem, but contribute no audio objectives.
                if plant.load_ohm is None:
                    from socd.opt.screen import _evaluate

                    loop, failed = model.screen_batch(x[None], plant)
                    metrics, limits = _evaluate(loop, 'screen', OPTIONS, spec.requirements, None)
                    if failed is not None:
                        limits['unresolved_realization'] = failed
                    case['screen'] = all(np.isfinite(v[0]) and v[0] <= 0 for v in limits.values())
                else:
                    check = replace(spec, plants=(plant,), measurements=stage1.TESTS).evaluate(x[None], options=OPTIONS)
                    case['screen'] = check.feasible[0]
                    metrics = check.diagnostics
                case.update(radius=metrics['normal_max_radius'][0], idle_hz=metrics['idle_hz'][0])
                if switching and case['screen']:
                    case.update(measure(model.amplifier(x, plant), plant))
            except FAILURES as exc:
                case['error'] = f'{type(exc).__name__}: {exc}'
    return cases


def report(row, cases):
    def passes(r):
        return str(r['screen']) == 'True' and not r['error']

    checks = [r for r in cases if str(r['switching']) == 'True']
    if len(cases) != 44 or len(checks) != 4:
        raise ValueError('incomplete validation')
    counts = {g: sum(passes(r) for r in cases if r['group'] == g) for g in ('train', 'driver', 'stress')}
    worst = {k: np.max([float(r[k]) for r in checks]) for k in (
        'standard_thd_db', 'standard_imd_db', 'rated_thd_db', 'rated_imd_db', 'peak_db')}
    ok = counts['train'] == 11 and counts['driver'] == 24 and np.isfinite(list(worst.values())).all()
    ok = ok and stage1.TESTS.distortion(worst['standard_thd_db'], worst['standard_imd_db']) <= 0
    return dict(row, **counts, **worst, passed=bool(ok))


def run(root, workers):
    out = root/'checks'
    out.mkdir(exist_ok=True)
    picks, reports = {}, []
    for seed, order, family in product(stage1.SEEDS, stage1.ORDERS, stage1.FAMILIES):
        path = root/f'{order}-{family}-{seed}.csv'
        if path.exists():
            pick = stage1.summarize(read(path), order)
            if pick['feasible_rows']:
                picks[out/path.name] = pick
    with joint.pool_for(workers) as pool:
        pending = {pool.submit(validate, row): path for path, row in picks.items() if not path.exists()}
        for future in as_completed(pending):
            path = pending[future]
            _csv(path, future.result())
            print(path.name, flush=True)
    for path, row in picks.items():
        reports.append(report(row, read(path)))
    if reports:
        _csv(root/'validation.csv', reports)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, required=True)
    args = parser.parse_args()
    run(args.out, args.workers)
