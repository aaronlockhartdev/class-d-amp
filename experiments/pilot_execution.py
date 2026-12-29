"""Pipeline the global pilot, selecting switching loads before exhaustive confirmation."""
import argparse
import json
import os
from dataclasses import asdict
from functools import partial
from itertools import product
from pathlib import Path
from time import perf_counter

if __name__ == '__main__':
    # Set before importing NumPy/Numba; spawned switching workers inherit these limits.
    for name in ('NUMBA_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS'):
        os.environ[name] = '1'

import numpy as np

from socd.opt import Resources
from socd.opt.benchmark import _csv
from socd.opt.study import SCORING, _save

from .global_pilot import GENERATIONS, JOBS, POPULATION, envelope, prepare
from .pilot_fidelity import score, shortlist
from .pilot_validation import OPTIONS, finalists, measure, read, scan
from .representations import FAMILIES

# The bare transfer function bypasses the LC and load, so cannot compete here.
WIDE_JOBS = tuple((seed, family, order, method)
                  for order in (6, 8, 3, 4, 5, 7, 9, 10, 11, 12)
                  for family in FAMILIES if family != 'transfer'
                  for seed, method in product(range(961, 965), ('nsga2', 'moead')))
WIDE_POPULATION, WIDE_GENERATIONS = 128, 32
RECOVERY = ('startup', 'clip_positive', 'clip_negative')


def select(checks, count):
    """In-spec checks only, including the open-circuit safety constraint."""
    if any(c['failed'] for c in checks):
        return []
    return shortlist([c for c in checks if c['status'] != 'safety'], count)


def summarize(design, checks, boundary, plants):
    normal = checks[:boundary]
    loaded = [c for c in normal if plants[int(c['plant'])].load_ohm is not None]
    measured = [c for c in loaded if c['status'] == 'ok']
    failed = any(c['failed'] for c in normal) or any(c['status'] not in ('ok', 'unmeasured') for c in loaded)
    full = not failed and len(measured) == len(loaded)
    row = dict(design, result='rejected' if failed else 'verified' if full else 'sampled',
               measured=len(measured), loaded=len(loaded),
               stress_failures=sum(c['status'] != 'ok' for c in checks[boundary:])
               if full and all(c['status'] != 'unmeasured' for c in checks[boundary:]) else '',
               gain_db=min(float(c['gain_db']) for c in loaded) if not failed else np.nan,
               excess_db=max(score(measured)) if not failed else np.nan)
    for metric in ('thd_db', 'imd_db'):
        row[metric] = max(float(c[metric]) for c in measured) if not failed else np.nan
    for scenario in RECOVERY:
        row[scenario] = all(c[scenario] == 'recovered' for c in measured) if full else ''
    return row


def verify(directory, designs, plants, boundary, backend, count, exhaustive, *, recovery=False):
    directory.mkdir(exist_ok=True)
    manifest = directory/'designs.csv'
    if manifest.exists() and read(manifest) != [{k: str(v) for k, v in d.items()} for d in designs]:
        raise ValueError(f'{directory}: finalists changed')
    _csv(manifest, designs)
    path = directory/'scans.csv'
    if path.exists():
        rows = read(path)
    else:
        batches = yield 'scan', partial(scan, predict=True), [(designs, i, p, backend) for i, p in enumerate(plants)]
        rows = [c for group in zip(*batches, strict=True) for c in group]
        _csv(path, rows)
    by_name = {d['design']: d for d in designs}
    if [(c['design'], int(c['plant'])) for c in rows] != [(n, i) for n in by_name for i in range(len(plants))]:
        raise ValueError(f'{path}: incomplete or reordered checks')
    groups = [rows[i:i+len(plants)] for i in range(0, len(rows), len(plants))]

    def simulate(stage, selected):
        if not selected:
            return
        path = directory/f'{stage}.csv'
        if path.exists():
            results = read(path)
            if [(r['design'], int(r['plant'])) for r in results] != [(c['design'], int(c['plant'])) for c in selected]:
                raise ValueError(f'{path}: switching selection changed')
        else:
            tasks = [(by_name[c['design']], plants[int(c['plant'])]) for c in selected]
            results = yield 'switching', measure, tasks
            _csv(path, [dict(r, design=c['design'], plant=c['plant']) for c, r in zip(selected, results, strict=True)])
        for c, result in zip(selected, results, strict=True):
            c.update(result)

    samples = [select(g[:boundary], count) for g in groups]
    yield from simulate('sample', [c for subset in samples for c in subset])
    remaining = []
    for group, sample in zip(groups, samples, strict=True):
        if not sample or any(c['status'] != 'ok' for c in sample):
            continue
        if exhaustive or max(score(sample)) <= 0 or (
                recovery and all(c[s] == 'recovered' for c in sample for s in RECOVERY)):
            remaining.extend(c for c in group if c['status'] == 'unmeasured')
    yield from simulate('confirm', remaining)
    return [summarize(d, g, boundary, plants) for d, g in zip(designs, groups, strict=True)]


def run(root, resources, *, resume=False, count=2, exhaustive=False, analysis_processes=False, wide=False):
    if count < 1:
        raise ValueError('need at least one load per metric')
    backend = 'cuda' if resources.gpu_streams else 'cpu'
    jobs = WIDE_JOBS if wide else JOBS
    population, generations = (WIDE_POPULATION, WIDE_GENERATIONS) if wide else (POPULATION, GENERATIONS)
    search = prepare(root, backend, resume, population=population, generations=generations)
    train, unseen, stress = envelope()
    plants = train + unseen + stress
    out = root/'execution'
    out.mkdir(exist_ok=resume)
    config = {'version': 1, 'scoring': SCORING, 'options': asdict(OPTIONS), 'backend': backend,
              'count': count, 'exhaustive': exhaustive}
    if wide:
        config.update(jobs=jobs, population=population, generations=generations, recovery=True)
    manifest = out/'config.json'
    if manifest.exists() and json.loads(manifest.read_text()) != json.loads(json.dumps(config)):
        raise ValueError('incompatible verification plan')
    _save(manifest, config)
    searches, summary = {}, {}
    start = perf_counter()

    def group(order, family):
        batch = [j for j in jobs if j[1:3] == (family, order)]
        results = yield 'search', search, batch
        searches.update(zip(batch, results, strict=True))
        _csv(root/'searches.csv', [searches[j] for j in jobs if j in searches])
        designs = list(finalists(root, results, evaluations=population*generations))
        print(f'{perf_counter()-start:.1f}s {len(searches)}/{len(jobs)} searches, {order}-{family}:',
              len(designs), 'Pareto rows', flush=True)
        if designs:
            rows = yield from verify(out/f'{order}-{family}', designs, plants, len(train+unseen), backend, count,
                                     exhaustive, recovery=wide)
            summary.update((r['design'], r) for r in rows)
            _csv(out/'summary.csv', [summary[name] for name in sorted(summary)])
            print(f'{perf_counter()-start:.1f}s {order}-{family}:', len(summary), 'designs checked', flush=True)

    groups = dict.fromkeys((order, family) for _, family, order, _ in jobs)
    timing = resources.execute((group(*key) for key in groups), analysis_processes=analysis_processes)
    stats = dict(timing, resources=asdict(resources), analysis_processes=analysis_processes, designs=len(summary),
                 verified=sum(r['result'] == 'verified' for r in summary.values()),
                 targets=sum(r['result'] == 'verified' and float(r['excess_db']) <= 0 for r in summary.values()))
    if wide:
        recovered = [r for r in summary.values() if r['result'] == 'verified' and all(r[s] for s in RECOVERY)]
        stats.update(recovered=len(recovered), recovered_targets=sum(float(r['excess_db']) <= 0 for r in recovered))
    _save(out/'timing.json', stats)
    print(stats, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--cpu-workers', type=int, default=min(28, os.process_cpu_count() or 1))
    parser.add_argument('--gpu-streams', type=int, default=0, help='nonblocking CUDA streams (0: CPU only)')
    parser.add_argument('--analysis-processes', action='store_true',
                        help='separate CUDA contexts for CPU-heavy state-space stability checks')
    parser.add_argument('--wide', action='store_true',
                        help='orders 3–12, eight fixed-LC families, four seeds, 128 × 32; also confirm recovery hits')
    parser.add_argument('--loads', type=int, default=2, help='worst predicted loads per distortion metric')
    parser.add_argument('--exhaustive', action='store_true', help='confirm every tracking pass, regardless of distortion or recovery')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    run(args.directory, Resources(args.cpu_workers, args.gpu_streams), resume=args.resume, count=args.loads,
        exhaustive=args.exhaustive, analysis_processes=args.analysis_processes, wide=args.wide)
