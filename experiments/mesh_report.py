"""Paired mesh comparisons; diagnostic cuts and controller roots never drive selection."""
import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.linalg import eigvals

from .graph_ablate import ablate
from .graph_report import corners, key, validated
from .mesh import ARMS, features, network
from .mesh_check import CORNERS, winners
from .study_plant import Corner, matrices


def coordinates(r):
    return np.fromstring(r['coordinates'], sep=' ')


def cuts(x, n):
    feeds, edges = network(x, n)
    active = np.flatnonzero(edges[:, 1])
    plain = x.copy()
    base, empty = network(plain, n)
    base[:, 0] = [n+1, *range(1, n)]
    base[:, 1:] = [1., 0.]
    empty[:] = 0.
    if len(active) > 1 or not np.array_equal(feeds[:, :2], base[:, :2]):
        for i in active:
            y = x.copy()
            network(y, n)[1][i] = 0.
            yield f'edge{i+1}', y
    yield 'all', plain


def roots(r):
    """Terminal voltage to comparator with current, reference and bridge taps held fixed."""
    f = r['forms']
    a, _, c = matrices(f, r['arch'], coordinates(r)[None], Corner(4.), False, float(r['trim']))
    # Cut out the LC and shunt damper. A Rosenbrock pencil avoids forming
    # a high-order polynomial. Drop cancelled pairs, e.g. idle RC slots.
    keep = np.delete(np.arange(2, a.shape[1]), 2*len(f))
    ctrl = a[0][np.ix_(keep, keep)]/1e6
    b = a[0, keep, 1:2]/1e6
    pencil = np.block([[ctrl, b], [c[:1, keep], np.zeros((1, 1))]])
    rhs = np.eye(len(keep)+1)
    rhs[-1, -1] = 0
    p = np.linalg.eigvals(ctrl)
    z = eigvals(pencil, rhs)
    z = z[np.isfinite(z)]

    def pairs(values, other):
        return sorted((abs(v)*1e3/(2*np.pi), -abs(v)/(2*v.real)) for v in values
                      if v.imag > 1e-6 and v.real < 0 and abs(v) < np.pi
                      and not np.any(abs(v-other) < 1e-6*abs(v)))

    return pairs(p, z), pairs(z, p)


def diagnostics(path, picks):
    rows = []
    for r in picks:
        if features(coordinates(r), len(r['forms']))['modified']:
            rows.extend(ablate(r, cuts=cuts))
    if rows:
        with path.with_stem('mesh-ablate').open('w', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    print('full cuts', Counter(r['status'] for r in rows if r['cut'] == 'all'))


def compare(final, subset, a, b):
    differences = [float(final[b, s, f]['loss'])-float(final[k]['loss'])
                   for k in subset for arm, s, f in [k] if arm == a and (b, s, f) in subset]
    if differences:
        print(a, 'vs', b, 'wins / pairs', sum(d > 0 for d in differences), '/', len(differences),
              'median advantage', round(np.median(differences), 3))


def report(path):
    final = {key(r): r for r in winners(path)}
    panel = [(c.ohms, c.henry, c.scale, c.lot) for c in CORNERS]
    checks = validated(path.with_stem('mesh-check'), {(k, c): r for k, r in final.items() for c in panel},
                       lambda r: (key(r), corners(r)))
    audio = validated(path.with_stem('mesh-audio'), final, key)
    with path.open() as file:
        batches = list(csv.DictReader(file))
    ready = set()
    for arm in ARMS:
        rows = [r for r in batches if r['arm'] == arm]
        keys = [k for k in final if k[0] == arm]
        recovered = [k for k in keys if all(int(checks[k, c]['qualified']) for c in panel)]
        complete = [k for k in recovered if all(int(checks[k, c]['complete']) for c in panel)]
        valid = [k for k in complete if audio[k]['status'] == 'ok']
        ready.update(valid)
        print(arm, 'batches, frozen, recovered, complete, audio:', len(rows), len(keys), len(recovered),
              len(complete), len(valid), 'mean final niches', np.mean([int(r['niches']) for r in rows
              if int(r['step']) == max(int(b['step']) for b in rows)]))
        print(' draws / viable / tested / passes:', *(sum(int(r[k]) for r in rows)
                                                       for k in ('draws', 'viable', 'tested', 'passed')))
        flags = {k: features(coordinates(final[k]), len(k[2])) for k in keys}
        if keys and arm != 'cascade':
            for label in flags[keys[0]]:
                print(' ', label, 'drawn / passed / selected / valid:',
                      *(sum(int(r[p+label]) for r in rows) for p in ('draw_', 'pass_')),
                      sum(flags[k][label] for k in keys), sum(flags[k][label] for k in valid))
    for label, subset in [('training', final), ('valid pairs', ready)]:
        print(label)
        for a, b in [('mesh', 'cascade'), ('diverse', 'cascade'), ('diverse', 'mesh')]:
            compare(final, subset, a, b)
    print('arm seed form | loss kHz | bridge 50/84/IMD | fixed 50/84/IMD | mΩ rejection | poles/zeros (kHz,Q)')
    for k in sorted(ready, key=lambda k: float(final[k]['loss'])):
        r, a = final[k], audio[k]
        print(*k, round(float(r['loss']), 2), round(float(r['hz'])/1e3, 2),
              *(round(float(a[p+j]), 2) for p in ('bridge', 'fixed') for j in ('50', '84', '_imd')),
              *(round(float(r[j]), 2) for j in ('mohm', 'reject_db')),
              *(np.round(pairs, 2).tolist() for pairs in roots(r)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('--ablate', action='store_true')
    args = parser.parse_args()
    if args.ablate:
        diagnostics(args.source, winners(args.source))
    else:
        report(args.source)
