"""Audit frozen exchange and recovery picks on the pilot, fresh draws and fresh corners."""
from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from socd.opt.benchmark import _csv

from .exchange import ARMS, LC, PARENTS
from .global_pilot import envelope
from .pilot_fidelity import score
from .pilot_validation import measure, read, scan
from .recovery_search import ARMS as RECOVERY_ARMS
from .recovery_search import STARTS
from .speakers import DATA, holdout


def panel():
    train, rest, _ = envelope()
    random = tuple(p for seed in (1431, 1432) for p in holdout((4., 8.), seed=seed))
    corners = list(product(*LC))
    edge = []
    for i, p in enumerate(holdout((4., 8.), seed=1433)):
        l, c, d = corners[i % len(corners)]
        edge.append(replace(p, inductance_h=l, capacitance_f=c, delay_s=d))
    plants = train + rest + random + tuple(edge)
    assert len(set(plants)) == len(plants) == 205
    return plants


def validate(directory, workers, backend):
    rows = [r for r in read(directory/'search.csv') if r.get('step', '2') == '2']
    parents, arms = (PARENTS, ARMS) if 'step' in rows[0] else (STARTS, RECOVERY_ARMS)
    assert [(r['parent'], r['arm']) for r in rows] == list(product(parents, arms))
    base = {r['design']: r for r in read(DATA/'global-pilot.csv')}
    plants = panel()
    groups = defaultdict(dict)
    for r in rows:
        parent = base[r['parent']]
        groups[r['parent']].setdefault(r['coordinates'], {'design': r['parent']+'/'+r['arm'],
            'order': int(parent['order']), 'family': parent['family'], 'coordinates': r['coordinates']})
    checks = defaultdict(list)
    jobs = [(list(group.values()), i, p, backend) for group in groups.values() for i, p in enumerate(plants)]
    ctx = get_context('spawn')
    with ProcessPoolExecutor(min(4, workers), mp_context=ctx) as pool:
        for batch in pool.map(scan, jobs):
            for check in batch:
                checks[check['design']].append(check)
    _csv(directory/'scans.csv', [s for batch in checks.values() for s in batch])
    todo = []
    for group in groups.values():
        for design in group.values():
            batch = checks[design['design']]
            assert [c['plant'] for c in batch] == list(range(len(plants)))
            # Always test the two recovery training loads, even on rejected picks.
            rejected = any(c['failed'] for c in batch)
            todo.extend((design, c) for c in batch if plants[c['plant']].load_ohm is not None
                        and not c['failed'] and (not rejected or c['plant'] < 2))
            if not rejected:
                assert sum(d is design for d, _ in todo) == len(plants)-1
    print(len(todo), 'switching checks', flush=True)
    with ProcessPoolExecutor(workers, mp_context=ctx) as pool:
        tasks = ((d, plants[c['plant']]) for d, c in todo)
        for (_, c), result in zip(todo, pool.map(measure, tasks, chunksize=3), strict=True):
            c.update(result)
    _csv(directory/'checks.csv', [s for batch in checks.values() for s in batch])
    for r in rows:
        batch = checks[groups[r['parent']][r['coordinates']]['design']]
        ok = [c for c in batch if c['status'] == 'ok']
        full = len(ok) == len(plants)-1
        for key, subset in [('pilot', batch[:109]), ('random', batch[109:173]), ('corners', batch[173:])]:
            r[key+'_failures'] = sum(bool(c['failed']) for c in subset)
        idle = np.array([c['idle_hz'] for c in batch])
        r['min_idle_gap_hz'] = min(idle.min()-400e3, 650e3-idle.max())
        r['min_radius_gap'] = 1-np.max([c['radius'] for c in batch])
        r['tracking'] = len(ok)
        r['worst_db'] = max(score(ok)) if full else ''
        r['startups'] = sum(c['startup'] == 'recovered' for c in ok) if full else ''
        r['both_clips'] = sum(c['clip_positive'] == c['clip_negative'] == 'recovered' for c in ok) if full else ''
        for key, c in zip(('nominal', 'driver'), batch[:2], strict=True):
            outcomes = (c[k] for k in ('startup', 'clip_positive', 'clip_negative'))
            r[key] = '/'.join(outcomes) if c['status'] == 'ok' else c['status']
    _csv(directory/'results.csv', rows)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--backend', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    validate(args.directory, args.workers, args.backend)
