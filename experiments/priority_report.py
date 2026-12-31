"""Compare paired seed winners with common qualification gates at all resolutions."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from .active_report import read
from .priorities import SEEDS

# Historical comparison only; new searches use fixed priorities.
ARMS = ('fixed', 'cycle', 'shuffle')

DATA = Path(__file__).with_name('data')


def report(source, size):
    winners = read(DATA/'priorities.csv')
    rows = defaultdict(list)
    for r in read(source):
        rows[r['forms'], r['policy'], float(r['ns'])].append(r)
    print(source.name, 'forms ranking selection | perfect runs | passes (1.25 ns) | median visits, deferrals, worst exit')
    for forms in ('LFLL', 'LFF'):
        groups = {(arm, key): [r[key] for r in winners if r['forms'] == forms and r['arm'] == arm]
                  for key in ('policy', 'alternative') for arm in ARMS}
        assert all(len(group) == len(SEEDS) for group in groups.values())
        for policy in ('1 0 10 1 0', '1 0 1 .8 0', '1 0 1 .8 180', '3 1 .2 .04 35'):
            groups['control', policy] = [policy]
        for (arm, key), group in groups.items():
            all_grids = [[v for ns in (5., 2.5, 1.25) for v in rows[forms, p, ns]] for p in group]
            assert all(len(g) == 3*size for g in all_grids)
            perfect = sum(all(int(v['passed']) for v in g) for g in all_grids)
            fine = [rows[forms, p, 1.25] for p in group]
            passed = sum(int(v['passed']) for g in fine for v in g)
            stats = [np.median([op(float(v[k]) for v in g) for g in fine]) for op, k in
                     ((sum, 'visits'), (sum, 'deferred'), (max, 'exit_us'))]
            print(forms, arm, key, perfect, passed, *(f'{x:.1f}' for x in stats))


if __name__ == '__main__':
    report(DATA/'priorities-check.csv', 72)
    report(DATA/'priorities-confirm.csv', 18)
