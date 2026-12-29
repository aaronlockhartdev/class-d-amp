"""Measure the six distortion stimuli individually at four coherent window lengths."""
import argparse
import csv
import gzip
import json
import multiprocessing as mp
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from socd._files import output as artifact
from socd._files import run_directory
from socd.opt import DEFAULT_OPTIONS
from socd.opt.benchmark import _csv

from .convergence import study

TONES = ('1k_25', '1k_50', '6k_25', '6k_50', 'imd_15', 'imd_20')
CYCLES = (2, 4, 8, 16)
FAST = (0, 2, 0, 8, 0, 2)
FINE = replace(DEFAULT_OPTIONS, harmonics=1500, cuda_workspace_mib=1024)


def extract(runs, output, *, holdout=False):
    """Separate stress test: span the estimated rankings of late-search finalists."""
    groups = defaultdict(list)
    with gzip.open(Path(__file__).with_name('data') / 'ranking.csv.gz', 'rt') as f:
        for r in csv.DictReader(f):
            if int(r['sample']) and int(r['feasible']):
                groups[f"{r['order']}-{r['seed']}-{r['method']}"].append(r)
    for name, group in groups.items():
        group.sort(key=lambda r: float(r['adaptive_db']))
        picked = [group[i] for i in np.linspace(0, len(group)-1, 8).round().astype(int)]
        if holdout:
            picked = [r for r in group if r not in picked]
        points = []
        for r in picked:
            generation, row = divmod(int(r['index']), 128)
            with np.load(runs / name / f'screen/{generation+1:06d}.npz') as data:
                assert data['objectives/distortion_db'][row] == float(r['screen_db'])
                points.append(data['points'][row])
        with artifact(output / f'{name}.npz') as temp:
            np.savez(temp, points=points, holdout=holdout,
                     expected=[float(r['measured_db']) for r in picked])


def measure(job, *, plan=None):
    order, point, holdout = job
    p = study(order)
    m = p.measurements
    amp = p.space.amplifier(point, p.plants[0])
    target = np.mean(p.requirements.idle_frequency_range_hz)
    bench = amp.at_idle(options=FINE, target_frequency_hz=target)
    hz = bench.branches[0].refined_frequency_hz.item()
    gain = abs(bench.response([f for f, _ in m.thd]+list(m.imd_tones)))
    out = {'status': 'ok'}
    for cycles in (CYCLES if plan is None else dict.fromkeys(n for _, n in plan)):
        args = {'cycles': cycles, 'bandwidth_hz': m.bandwidth_hz}
        for i, tone in enumerate(TONES):
            if (holdout and cycles != FAST[i]) or (plan is not None and (tone, cycles) not in plan):
                continue
            key = f'{tone}_{cycles}'
            start = perf_counter()
            try:
                if i < len(m.thd):
                    f, a = m.thd[i]
                    r = bench.distortion(f, a/gain[i], **args)
                    score = r.thd_db - m.thd_target_db
                    carriers = r.amplitudes[:1]
                else:
                    a = m.imd_levels[i-len(m.thd)]
                    r = bench.imd(m.imd_tones, a/gain[-2:], **args)
                    score = r.imd_db - m.imd_target_db
                    carriers = r.amplitudes[:2]
                if not (np.isfinite(score) and abs(carriers/a-1).max() <= .01
                        and r.switching_frequency_hz > hz/2 and r.max_switching_gap_s < 5/hz):
                    out['status'] = 'off_target'
                    score = np.nan
            except (ArithmeticError, ValueError, np.linalg.LinAlgError):
                out['status'] = 'unresolved'
                score = np.nan
            out[key] = score
            out[f'ms_{key}'] = 1000*(perf_counter()-start)
    return out


def run(path, pool, backend):
    order, seed, method = path.stem.split('-')
    p = study(int(order))
    with np.load(path) as data:
        x = data['points']
        holdout = bool(data.get('holdout', False))
        tasks = [pool.submit(measure, (int(order), point, holdout)) for point in x]
        if 'expected' not in data:
            ev = p.evaluate(x, mode='adaptive', options=replace(FINE, backend=backend))
        rows = []
        for i, task in enumerate(tasks):
            row = {'order': order, 'seed': seed, 'method': method, 'row': i}
            if 'expected' in data:
                row.update(expected=data['expected'][i])
            else:
                row.update(own=int(data['own'][i]), shared=int(data['shared'][i]),
                           passed=int(data['feasible']), feasible=int(ev.feasible[i]),
                           gain=ev.objectives['audio_gain_db'][i], estimate=ev.objectives['distortion_db'][i])
            row.update(task.result())
            if row['status'] != 'ok':
                raise ValueError(f"{path.stem} row {i}: {row['status']}")
            if 'expected' in row and not holdout:
                # The saved ranking used a Hann window. Re-windowing the same
                # 16 cycles moved the worst score by up to 0.044 dB.
                np.testing.assert_allclose(max(row[f'{t}_16'] for t in TONES), row['expected'], atol=.05)
            rows.append(row)
    _csv(path.parent / 'measurements' / path.with_suffix('.csv').name, rows)
    print(path.stem, len(rows), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--extract', type=Path, help='extract late finalists from original convergence runs and exit')
    parser.add_argument('--holdout', action='store_true', help='use remaining ranking rows and just the 2/8/2 tests')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--backend', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    if args.extract:
        run_directory(args.directory, 'stimuli-input', {'source': str(args.extract.resolve()),
                                                        'holdout': args.holdout})
        return extract(args.extract, args.directory, holdout=args.holdout)
    if args.holdout:
        parser.error('--holdout applies to --extract; the measurement plan is saved with the points')
    manifest = args.directory / 'manifest.json'
    if not manifest.is_file() or json.loads(manifest.read_text()).get('kind') not in ('stimuli-input', 'formulations'):
        parser.error('expected an extraction or formulations run')
    run_directory(args.directory / 'measurements', 'stimuli', {'backend': args.backend}, resume=args.resume)
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context('spawn')) as pool:
        for path in sorted(args.directory.glob('*.npz')):
            if not (args.directory / 'measurements' / path.with_suffix('.csv').name).exists():
                run(path, pool, args.backend)


if __name__ == '__main__':
    main()
