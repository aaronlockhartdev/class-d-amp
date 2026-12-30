"""Response and operating diversity of the archived passive batch winners."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform

from .circuits import plant, sample
from .generation import GRAPHS, modes, run, screen

FREQUENCIES = np.geomspace(20, 2e6, 81)


def profile(row):
    idx = int(row['graph'])
    graph = GRAPHS[idx]
    u = np.random.default_rng([2718, idx]).random((256, sum(map(len, graph))+1))
    values = sample(graph, u[[int(row['pick'])], :-1], row['arm'] != 'A')
    t = float(row['delay_s'])
    data = {k: row[k] for k in ('graph', 'arm', 'pick', 'radius', 'delay_s')}
    for load in (4, 8, np.inf):
        system = plant(graph, values, load)
        result = screen(*modes(system), np.array([t]))[0]
        assert result[1] and result[4] > 0
        data[f'hz_{load}'] = result[4]
        if load == 4:
            a, b, obs = (x[0] for x in system)
            s = 2j*np.pi*np.r_[0, FREQUENCIES]
            x = np.linalg.solve(s[:, None, None]*np.eye(len(b))-a, b)
            sense, out = obs @ x.T
            ratio = sense/out
            data['dc_db'] = 20*np.log10(abs(ratio[0]))
            normalized = ratio[1:]/ratio[0]
            data.update({f'db{i}': d for i, d in enumerate(20*np.log10(abs(normalized)))})
            data.update({f'deg{i}': d for i, d in enumerate(np.angle(normalized, deg=True))})
    return [data]


def distances(rows):
    def distance(fields, unit):
        return pdist(np.array([[float(row[k]) for k in fields] for row in rows]), 'chebyshev')/unit

    shape = np.maximum(distance([f'db{i}' for i in range(len(FREQUENCIES))], .5),
                       distance([f'deg{i}' for i in range(len(FREQUENCIES))], 3.))
    operation = np.maximum(distance(['hz_4', 'hz_8', 'hz_inf'], 10e3), distance(['radius'], .05))
    absolute = np.maximum(distance(['dc_db'], 1.), distance(['delay_s'], 5e-9))
    return {'shape': shape, 'operation': operation, 'joint': np.maximum(shape, operation),
            'physical': np.maximum.reduce([shape, operation, absolute])}


def groups(rows):
    best = {}
    for row in sorted(rows, key=lambda x: float(x['radius'])):
        best.setdefault(row['graph'], row)
    reps = sorted(best.values(), key=lambda x: int(x['graph']))
    assert len(reps) == 350
    for name, d in distances(reps).items():
        tree = linkage(d, method='complete')
        labels = [fcluster(tree, k, criterion='distance') for k in (.5, 1., 2.)]
        near = squareform(d)
        np.fill_diagonal(near, np.inf)
        print(name, 'clusters', [len(set(x)) for x in labels], 'singleton',
              sum(n == 1 for n in Counter(labels[1]).values()), 'has neighbor', (near.min(axis=1) <= 1).sum())
        for i, rep in enumerate(reps):
            rep[name] = labels[1][i]
            rep[name+'_near'] = reps[np.argmin(near[i])]['graph']
    return reps


def report(rows):
    by_graph = defaultdict(list)
    for row in rows:
        by_graph[row['graph']].append(row)
    repeat = [group for group in by_graph.values() if len(group) > 1]
    print('multi-arm graphs', len(repeat), 'different settings outside threshold',
          Counter(k for group in repeat for k, d in distances(group).items() if d.max() > 1))
    return groups(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('runs/behavior.csv'))
    parser.add_argument('--workers', type=int, default=10)
    args = parser.parse_args()
    folder = Path(__file__).parent/'data'
    temp = args.out.with_suffix('.profiles.csv')
    with (folder/'generation-passive.csv').open() as f:
        run(profile, [r for r in csv.DictReader(f) if r['pick']], temp, args.workers)
    with temp.open() as f:
        reps = report(list(csv.DictReader(f)))
    keys = [k for k in reps[0] if not k.startswith(('db', 'deg'))]
    with args.out.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(reps)
