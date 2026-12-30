"""Matched local searches with fixed or co-designed output LC and controller."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution
from scipy.stats import qmc

from socd._files import run_directory
from socd.opt import Plant
from socd.opt.benchmark import _csv
from socd.opt.loads import _PlantBatch
from socd.opt.screen import DEFAULT_TESTS
from socd.opt.verify import distortion

from .convergence import study
from .decomposition import winners
from .global_pilot import envelope
from .impedance import BAND
from .input_synthesis import Input
from .pilot_validation import OPTIONS
from .speakers import SCREEN, holdout

BASE = Plant(4.)
F0 = 1/(2*np.pi*np.sqrt(BASE.inductance_h*BASE.capacitance_f))
Z0 = np.sqrt(BASE.inductance_h/BASE.capacitance_f)
FILTER = ((29e3, 43e3), (2.5, 7.5))
SEEDS, TEST = (1457, 1458), 1459
TONES = (2000, 3000, 7000)
PROFILE_HZ = (1000, 6000)
PEAK = .84
RIPPLE = .10  # Peak-to-peak A per V of bridge peak, estimated at minimum allowed idle rate.


def components(f0, z0):
    return z0/(2*np.pi*f0), 1/(2*np.pi*f0*z0)


def retune(plant, l_h, c_f, delay_s=None):
    # Preserve each sampled plant's fractional tolerances around the candidate's nominal values.
    delay = plant.delay_s if delay_s is None else delay_s*(plant.delay_s/BASE.delay_s)
    return replace(plant, inductance_h=l_h*(plant.inductance_h/BASE.inductance_h),
                   capacitance_f=c_f*(plant.capacitance_f/BASE.capacitance_f), delay_s=delay)


def problem(family, plants, peak, *, model=None):
    if not .5 <= peak < 1:
        raise ValueError('expected peak modulation in [0.5, 1)')
    req = BAND.with_modulation(peak)
    req = replace(req, characterization_duty_range=req.stability_duty_range)
    if model is None:
        model = Input(family, (1., 0.)).model
    return replace(study(model.order), space=model, plants=plants, requirements=req)


def evaluate(spec, x, f0, z0, options, delay_s=None):
    l_h, c_f = components(f0, z0)
    plants = tuple(retune(p, l_h, c_f, delay_s) for p in spec.plants)
    check = replace(spec, plants=plants).evaluate(x[None], options=options)
    return _score(check, 0, check.feasible[0], x, f0, z0, l_h, c_f)


def _score(check, i, passed, x, f0, z0, l_h, c_f):
    ripple = 1/(2*.9*l_h*BAND.idle_frequency_range_hz[0])
    gain = check.objectives['audio_gain_db'][i]
    excess = check.objectives['distortion_db'][i]
    feasible = passed and ripple <= RIPPLE
    if feasible:
        cost = excess + 2*max(0., 55-gain)
    else:
        violation = sum(max(0., float(v[i])) if np.isfinite(v[i]) else 1. for v in check.constraints.values())
        cost = 1000 + violation + max(0., ripple/RIPPLE-1)
    return {'f0_hz': f0, 'z0_ohm': z0, 'l_h': l_h, 'c_f': c_f, 'ripple_bound': ripple,
            'feasible': feasible, 'estimate_db': excess, 'gain_db': gain, 'cost': cost,
            'coordinates': json.dumps(x.tolist())}


def population(spec, x, f0, z0, options, delay_s):
    """One scan per corner, not per (candidate, corner). Preserve DE row order."""
    l_h, c_f = components(f0, z0)
    batches = []
    for plant in spec.plants:
        tuned = tuple(retune(plant, ind, cap, d) for ind, cap, d in zip(l_h, c_f, delay_s, strict=True))
        batches.append(_PlantBatch(tuned, np.array([p.delay_s for p in tuned])))
    check = spec._evaluate(x, 'screen', options, batches)
    return [_score(check, i, passed, x[i], f0[i], z0[i], l_h[i], c_f[i])
            for i, passed in enumerate(check.feasible)]


def depths(peak):
    if not .5 < peak < 1:
        raise ValueError('the depth profile needs peak modulation above 0.5 and below 1')
    return (.25, .5, (.5+peak)/2, peak)


def profile_tests(peak):
    return replace(DEFAULT_TESTS, thd=tuple(product(PROFILE_HZ, depths(peak))))


def search(task, *, measurements=DEFAULT_TESTS, extra_plants=(), min_delay_ns=None, model=None):
    family, center, arm, seed, peak, generations = task
    spec = problem(family, envelope()[0] + extra_plants, peak, model=model)
    if arm == 'profile':
        measurements = profile_tests(peak)
    spec = replace(spec, measurements=measurements)
    n = spec.space.dimension
    if center is None:
        bounds = [(0., 1.)] * n
    else:
        bounds = list(zip(np.maximum(0., center-.075), np.minimum(1., center+.075), strict=True))
    if arm != 'fixed':
        bounds.extend(np.log(FILTER))
    draws = qmc.Sobol(n+2, seed=seed).random_base2(5 if center is None else 4)[:, :len(bounds)]
    if min_delay_ns is not None:
        # Even the slowest allowed idle half-cycle must contain the +5% delayed edge.
        ceiling_ns = 1e9/(2*BAND.idle_frequency_range_hz[0]*1.05)
        if not 0 < min_delay_ns < ceiling_ns or center is not None or arm == 'fixed':
            raise ValueError('expected a feasible positive delay floor for a full-domain joint search')
        bounds.append(np.log([min_delay_ns, ceiling_ns]))
        # Preserve the original controller and LC Sobol points across all delay arms.
        ranks = np.random.default_rng(seed).permutation(len(draws))
        draws = np.column_stack((draws, (ranks+.5)/len(draws)))
    init = qmc.scale(draws, *np.transpose(bounds))
    if center is not None:
        init[0, :n] = center
        if arm != 'fixed':
            init[0, n:] = np.log([F0, Z0])
    rows = []

    def loss(points):
        size = points.shape[1]
        f0, z0 = np.exp(points[n:n+2]) if arm != 'fixed' else (np.full(size, F0), np.full(size, Z0))
        delays = np.exp(points[-1])*1e-9 if min_delay_ns is not None else [None]*size
        batch = population(spec, points[:n].T, f0, z0, SCREEN, delays)
        for row, delay_s in zip(batch, delays, strict=True):
            if delay_s is not None:
                row.update(min_delay_ns=min_delay_ns, delay_s=delay_s)
            rows.append(dict(family=family, arm=arm, seed=seed, index=len(rows), **row))
        return np.array([r['cost'] for r in batch])

    # Equal penalties on an infeasible population must not end a fixed-budget architecture trial.
    differential_evolution(loss, bounds, init=init, maxiter=generations-1, updating='deferred',
                           vectorized=True, polish=False, rng=seed, tol=0., atol=-1. if model is not None else 0.)
    return rows


def sustained(bench, hz, peak):
    """Measure tracking and in-band terminal THD from one 10 ms switching window."""
    count = int(DEFAULT_TESTS.bandwidth_hz // hz)
    tone = bench.distortion(hz, peak, harmonics=count, ramp_s=.005, settle_s=.005, cycles=hz//100)
    ok = (abs(tone.amplitudes[0]/peak-1) <= .01 and tone.switching_frequency_hz >= 200e3
          and tone.max_switching_gap_s <= 8e-6)
    return ok, tone.thd_db if ok else np.nan


def verify(task, *, imd_probes=()):
    row, index, plant, peak, levels = task
    x = np.array(json.loads(row['coordinates']))
    spec = problem(row['family'], (plant,), peak)
    scan = evaluate(spec, x, row['f0_hz'], row['z0_ohm'], OPTIONS, row.get('delay_s'))
    scaled = retune(plant, row['l_h'], row['c_f'], row.get('delay_s'))
    result = {'family': row['family'], 'arm': row['arm'], 'plant': index, 'screen': scan['feasible'],
              'distortion_db': np.nan, 'idle_ripple': np.nan, 'error': ''}
    if imd_probes:
        result.update(standard_thd_db=np.nan, standard_imd_db=np.nan)
        for a in imd_probes:
            result[f'imd_{200*a:g}_db'] = np.nan
    probes = [(hz, peak, str(hz)) for hz in TONES]
    probes.extend((hz, m, f'{hz}_at_{m:g}') for hz, m in product(PROFILE_HZ, levels))
    for _, _, label in probes:
        result[f'track_{label}'] = False
        result[f'peak_thd_{label}_db'] = np.nan
    try:
        # Measure capacitor voltage, not the bridge, for the sustained-output check.
        amp = Input(row['family'], (1., 0.)).pair(x, scaled, capacitor=True)[0]
        bench = amp.at_idle(target_frequency_hz=BAND.target_frequency_hz, options=OPTIONS)
        (idle, _), = bench._tone_states
        edges = amp.transient(3/bench.branches[0].refined_frequency_hz.item(), initial=idle).switching_times_s
        if len(edges) < 2:
            raise ArithmeticError('missing stable idle pulse')
        currents = [amp.transient(t, initial=idle).final_state.x[0] for t in edges[:2]]
        result['idle_ripple'] = abs(currents[1]-currents[0])
        for hz, depth, label in probes:
            try:
                result[f'track_{label}'], result[f'peak_thd_{label}_db'] = sustained(bench, hz, depth)
            except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
                result['error'] += f'{label}: {exc}; '
        # Keep the existing bridge-level THD/IMD specification independent of the new tone tests.
        bridge = spec.space.amplifier(x, scaled).at_idle(target_frequency_hz=BAND.target_frequency_hz, options=OPTIONS)
        check = distortion(bridge, speaker=scaled.speaker is not None)
        if check['status'] == 'ok':
            result['distortion_db'] = DEFAULT_TESTS.distortion(check['thd_db'], check['imd_db'])
            if imd_probes:
                result.update(standard_thd_db=check['thd_db'], standard_imd_db=check['imd_db'])
        else:
            result['error'] += check['status']
        if imd_probes:
            tones = DEFAULT_TESTS.imd_tones
            gain = np.abs(bridge.response(tones))
            if not np.all(np.isfinite(gain) & (gain > 0)):
                raise ArithmeticError('invalid two-tone gain')
            idle_hz = bridge.branches[0].refined_frequency_hz.item()
            for a in imd_probes:
                try:
                    pair = bridge.imd(tones, a/gain, bandwidth_hz=DEFAULT_TESTS.bandwidth_hz,
                                      cycles=16 if scaled.speaker is not None else None)
                    if (np.max(abs(pair.amplitudes[:2]/a-1)) <= .01 and pair.switching_frequency_hz > idle_hz/2
                            and pair.max_switching_gap_s < 5/idle_hz):
                        result[f'imd_{200*a:g}_db'] = pair.imd_db
                    else:
                        result['error'] += f'IMD {200*a:g}%: off target; '
                except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
                    result['error'] += f'IMD {200*a:g}%: {exc}; '
    except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
        result['error'] += str(exc)
    return result


def replay(pool, frozen, loads, peak, levels, measure):
    """Replay a physical design only once per load, regardless of search metadata."""
    def key(r):
        return r['family'], r['coordinates'], r['l_h'], r['c_f'], r.get('delay_s')

    unique = {key(r): r for r in frozen}
    tasks = [(r, i, p, peak, levels) for r in unique.values() for i, p in enumerate(loads)]
    # Long speaker ring-downs first; restore the original load and pick order below.
    tasks.sort(key=lambda task: task[2].speaker is None)
    results = {(key(r), i): v for (r, i, *_), v in zip(tasks, pool.map(measure, tasks), strict=True)}
    for row in frozen:
        yield row, [results[key(row), i] for i in range(len(loads))]


def compute_args(parser):
    parser.add_argument('--workers', type=int, default=os.process_cpu_count() or 1,
                        help='maximum CPU processes, including GPU hosts')
    parser.add_argument('--gpu-workers', type=int, default=0,
                        help='use N spawned CUDA processes for population scans; switching stays on CPU')


def _init_worker(cuda):
    from socd.opt.execution import _worker

    _worker(cuda)
    if cuda:
        global SCREEN
        SCREEN = replace(SCREEN, backend='cuda')


def pool_for(workers, gpu_workers=0):
    if not 0 <= gpu_workers <= workers or workers < 1:
        raise ValueError('need 0 <= gpu-workers <= workers and positive workers')
    return ProcessPoolExecutor(gpu_workers or workers, mp_context=get_context('spawn'),
                               initializer=_init_worker, initargs=(bool(gpu_workers),))


def run(root, workers, peak, generations, *, profile=False, gpu_workers=0):
    picks = winners()
    train = envelope()[0]
    problem('broad', train, peak)
    if generations < 1:
        raise ValueError('need at least one generation')
    arms = ('joint', 'profile') if profile else ('fixed', 'joint')
    seeds, test = ((1461, 1462), 1463) if profile else (SEEDS, TEST)
    levels = depths(peak) if profile else ()
    run_directory(root, 'joint-filter', {'seeds': seeds, 'validation': test, 'peak': peak, 'tones': TONES,
                                         'arms': arms, 'depths': levels, 'profile_hz': PROFILE_HZ,
                                         'gpu_workers': gpu_workers, 'generations': generations, 'filter': FILTER, 'ripple': RIPPLE,
                                         'designs': {f: x.tolist() for f, x in picks.items()}})
    with pool_for(workers, gpu_workers) as pool:
        tasks = [(f, x, arm, seed, peak, generations) for (f, x), arm, seed in product(picks.items(), arms, seeds)]
        rows = [r for batch in pool.map(search, tasks) for r in batch]
        _csv(root/'search.csv', rows)
        frozen = []
        for f, arm in product(picks, arms):
            group = [r for r in rows if r['family'] == f and r['arm'] == arm]
            best = min(group, key=lambda r: r['cost'])
            frozen.append(dict(best, evaluations=len(group), eligible=sum(r['feasible'] for r in group)))
        _csv(root/'frozen.csv', frozen)
        print('Frozen picks:', [(r['family'], r['arm'], r['eligible']) for r in frozen], flush=True)
        loads = tuple(holdout((4., 8.), seed=test))
    with pool_for(workers) as pool:
        checks = [dict(v, arm=r['arm']) for r, cases in replay(pool, frozen, loads, peak, levels, verify)
                  for v in cases]
        _csv(root/'validation.csv', checks)
        report = []
        for r in frozen:
            cases = [v for v in checks if (v['family'], v['arm']) == (r['family'], r['arm'])]
            report.append(dict(r, loads=len(cases), screen=sum(v['screen'] for v in cases),
                               operating_pass=r['feasible'] and all(v['screen'] and all(
                                   ok for k, ok in v.items() if k.startswith('track_')) for v in cases),
                               tones=sum(v[f'track_{hz}'] for v in cases for hz in TONES),
                               peak_thd_db=np.max([v[f'peak_thd_{hz}_db'] for v in cases for hz in TONES]),
                               drivers=sum(v[f'track_{hz}'] for v in cases if loads[v['plant']].speaker for hz in TONES),
                               distortion=sum(v['distortion_db'] <= 0 for v in cases),
                               worst_db=np.max([v['distortion_db'] for v in cases]),
                               max_ripple=np.max([v['idle_ripple'] for v in cases])))
            for m in levels:
                labels = [f'{hz}_at_{m:g}' for hz in PROFILE_HZ]
                report[-1][f'tracked_{m:g}'] = sum(v[f'track_{k}'] for v in cases for k in labels)
                report[-1][f'thd_{m:g}_db'] = np.max([v[f'peak_thd_{k}_db'] for v in cases for k in labels])
        _csv(root/'summary.csv', report)
    print(f'Saved {root}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    compute_args(parser)
    parser.add_argument('--modulation-depth', '--peak', dest='peak', type=float, default=PEAK,
                        help='steady stability and sustained-tone depth as a fraction, e.g. 0.84')
    parser.add_argument('--generations', type=int, default=12)
    parser.add_argument('--depth-profile', action='store_true',
                        help='compare joint LC searches with moderate vs four-level THD objectives')
    args = parser.parse_args()
    run(args.out, args.workers, args.peak, args.generations, profile=args.depth_profile, gpu_workers=args.gpu_workers)
