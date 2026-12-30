"""Replay paired winners with an independent scan and delay perturbations."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from socd.sim import Loop

from .circuits import plant, sample
from .conditioning import COUNT, SEEDS, TARGETS
from .generation import GRAPHS, run
from .generation_check import GRID, OPTIONS


def panel(path):
    by_graph = defaultdict(dict)
    with path.open() as f:
        for row in csv.DictReader(f):
            by_graph[int(row['graph'])][int(row['seed']), row['arm']] = row
    arms = [str(k) for k in TARGETS]
    fixed = max(arms, key=lambda k: sum(int(g[SEEDS[0], k]['clean']) for g in by_graph.values()))
    print('global', fixed)
    local = []
    common = []
    for idx, group in by_graph.items():
        best = max(arms, key=lambda k: (int(group[SEEDS[0], k]['clean']), int(k)))
        local.append(sum(int(group[s, best]['clean']) for s in SEEDS[1:]))
        candidates = [group[SEEDS[-1], arm] for arm in ('575', fixed, 'multi')]
        if all(r['pick'] for r in candidates):
            common.append(idx)
    print('per-graph passes', sum(local), 'coverage', np.count_nonzero(local), 'shared graphs', len(common))
    rng = np.random.default_rng(441)
    for idx in rng.choice(common, 64, replace=False):
        for arm in ('575', fixed, 'multi'):
            yield by_graph[idx][SEEDS[-1], arm]
    followup = ('575', '600', '625', '640', 'multi', 'guard')
    eligible = [idx for idx, g in by_graph.items() if all(g[413, arm]['pick'] for arm in followup)]
    print('guard study shared graphs', len(eligible))
    for idx in rng.choice(eligible, 64, replace=False):
        for arm in followup:
            yield by_graph[idx][413, arm]


def verify(row):
    idx = int(row['graph'])
    graph = GRAPHS[idx]
    u = np.random.default_rng([int(row['seed']), idx]).random((COUNT, sum(map(len, graph))+1))
    values = sample(graph, u[[int(row['pick'])], :-1], True)
    rows = []
    for scale in (1., .95, 1.05):
        for load in (4., 8., np.inf):
            a, b, c = (x[0] for x in plant(graph, values, load))
            loop = Loop(a, b, c[0], delay=scale*float(row['delay_s']))
            stable = [branch for branch in loop.solve(GRID, options=OPTIONS).branches
                      if branch.duties[-1] == .5 and branch.stable[-1]]
            hz = stable[0].refined_frequency_hz[-1] if len(stable) == 1 else None
            ok = hz is not None and 400e3 <= hz <= 650e3 and np.array_equal(
                stable[0].duties, GRID) and stable[0].stable.all()
            rows.append({'seed': row['seed'], 'graph': idx, 'arm': row['arm'], 'scale': scale, 'load': load,
                         'modes': len(stable), 'hz': hz, 'passed': int(ok)})
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', type=Path, default=Path('runs'))
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    run(verify, panel(args.folder/'conditioning.csv'), args.folder/'conditioning-check.csv', args.workers)
