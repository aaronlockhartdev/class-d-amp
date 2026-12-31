"""Extend just the independent performance banks from the overlapping pilot."""
import csv
import multiprocessing
from pathlib import Path
from time import process_time

import numpy as np

from .challenge import DEAD_US, in_band, physical
from .evolution import remaining
from .generation import run
from .graph import batch
from .islands import switched
from .mesh_lots import sensitivity
from .parts import topology
from .parts_plant import RUN, links
from .staged import ARCH, ISLANDS, SEEDS, Parent, Stage, proposals, retain
from .study import ERRORS, encode
from .study_check import OFF, identity
from .study_panel import GRIDS_NS
from .study_plant import Corner, system, trials

OUT = Path('runs/discovery.csv')
ARMS = tuple(f'core-{i}' for i in range(ISLANDS))
VISITS = 128
FIELDS = ('loss', 'thd50', 'thd84', 'imd', 'mohm', 'reject_db', 'tracking', 'phase', 'trim')


class Discovery(Stage):
    def __init__(self):
        super().__init__(4)
        self.eligible = {}
        self.competitors = set()

    def observer(self, ids):
        def observe(keep, rows):
            self.competitors.update(ids[keep[rows[:, 2] > 0]])
        return observe

    def discover(self, i, m, hz):
        super().discover(i, m, hz)
        if in_band(hz):
            self.eligible[i] = hz


def search(task, *, visits=VISITS):
    seed, arm = task
    island = ARMS.index(arm)
    n = 2+(seed+island) % 4
    f = 'A'*n
    cores, rows = [], []
    for step in range(visits):
        clock = process_time()
        # Reproduce the pilot's discovery draws, skipping the other three visits.
        tick = 4*ISLANDS*step+island
        rng, extra = (np.random.default_rng([seed, tick, k]) for k in (91, 92))
        u, policies, valid = proposals(n, 'discovery', cores, [], rng, extra)
        trial = Discovery()
        trial.guide(f, u, valid)
        row = batch(seed, f, arm, ARCH, step, u, policies, [], rng, list(map(topology, u)),
                    trace=trial, valid=valid, trial=trial, discovery=True, retarget=False)
        cores = retain(cores+[Parent(rank, u[i], None) for i, rank in trial.ranks.items()])
        a = links(u)
        row.update(valid=int(valid.sum()), switches=int((a[:, :, 2] >= RUN).sum()),
                   detector_links=int(np.isin(a[:, :, :2], (3, 4)).any(axis=2).sum()),
                   refined=trial.checked, switched=trial.replays, unresolved=trial.failed,
                   discovered=len(trial.verified), best_core=min(trial.verified.values(), default=None),
                   eligible=len(trial.eligible), multimode=len(trial.competitors.intersection(trial.eligible)),
                   competitor=None, cpu_s=process_time()-clock)
        if trial.eligible:
            i = min(trial.eligible, key=trial.verified.get)
            row.update(zip(FIELDS, trial.metrics[i], strict=True))
            row.update(hz=trial.eligible[i][0], coordinates=encode(physical(u[[i]])[0]),
                       competitor=int(i in trial.competitors))
        rows.append(row)
        if (step+1) % 32 == 0:
            print(seed, arm, step+1, 'eligible', sum(r['eligible'] for r in rows), flush=True)
    return rows


def freeze(rows):
    # One winner per independent population. Never replace failed tone replays.
    picks = {}
    for r in rows:
        key = r['seed'], r['arm']
        if r['loss'] and (key not in picks or float(r['loss']) < float(picks[key]['loss'])):
            picks[key] = r
    return list(picks.values())


def replay(r):
    try:
        row, = sensitivity(r, lots=(0,))
    except AssertionError:
        # A failed cross-check invalidates this response, not the other islands' replays.
        row = dict(**identity(r, Corner(4.)), hz=None, error=None, phase=None, mohm=None,
                   reject_db=None, status='response mismatch')
    row.update(bridge50=None, bridge84=None, bridge_imd=None, tone_status='ok')
    try:
        x = np.fromstring(r['coordinates'], sep=' ')
        values = switched(r['forms'], ARCH, x, float(r['trim']), np.ones(3, bool))
        row.update(zip(('bridge50', 'bridge84', 'bridge_imd'), values, strict=True))
    except ERRORS as exc:
        row['tone_status'] = str(exc) or type(exc).__name__
    return [row]


def clean(r):
    """Existing held-out clean signals only. Both plant maps are the same fixed circuit."""
    from .loaded_check import CORNERS, PATTERNS

    x = np.fromstring(r['coordinates'], sep=' ')
    rows = []
    for corner in CORNERS:
        for ns in GRIDS_NS:
            row = dict(**identity(r, corner), ns=ns, passed=0, sat_us=None, slew_us=None, gap_us=None, error='')
            try:
                plant = system(r['forms'], ARCH, x, corner, float(r['trim']), ns)
                _, v, ok = trials(plant, corner, PATTERNS[-2:], OFF, len(r['forms']),
                                  dead_us=DEAD_US, wired=True, strict=True)
                row.update(passed=int(ok.sum()), sat_us=max(v[:, 4]), slew_us=max(v[:, 5]), gap_us=max(v[:, 9]))
            except ERRORS as exc:
                row['error'] = str(exc) or type(exc).__name__
            rows.append(row)
    return rows


if __name__ == '__main__':
    multiprocessing.set_start_method('spawn')
    pending = remaining(OUT, arms=ARMS, seeds=SEEDS, arch=ARCH, steps=VISITS)
    if pending:
        run(search, pending, OUT, 16, append=OUT.exists())
    with OUT.open() as file:
        picks = freeze(csv.DictReader(file))
    print(len(picks), 'frozen performance cores', flush=True)
    if picks:
        run(replay, picks, OUT.with_stem('discovery-audio'), 8)
        run(clean, picks, OUT.with_stem('discovery-clean'), 16)
