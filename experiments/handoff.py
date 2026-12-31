"""Small recovery and joint-refinement feasibility test on the clean 15007 core."""
import csv
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import combinations
from pathlib import Path

import numpy as np

from .challenge import DEAD_US, in_band, physical
from .discovery import ARCH, FIELDS, freeze, replay
from .evolution_check import qualify
from .generation import run
from .graph import batch
from .loaded import adjust
from .loaded_check import CORNERS, PATTERNS
from .parts import topology, valid_signal_paths
from .parts_plant import RUN, SAFE, R, links
from .staged import Stage, cost
from .study import ERRORS, TRAIN, encode
from .study_check import OFF
from .study_plant import system, trials

OUT = Path('runs/handoff.csv')
SEED = 15007


def source():
    with Path(__file__).with_name('data').joinpath('discovery.csv').open() as file:
        r, = [t for t in freeze(csv.DictReader(file)) if t['seed'] == str(SEED) and t['arm'] == 'core-0']
    return dict(r, arm='bare', policy=encode(OFF))


def genes(r):
    x = np.fromstring(r['coordinates'], sep=' ')
    # The loaded plant ignores the legacy damper coordinates. Undo physical() once.
    x[-5:-3] = 0.
    x[-3] *= 89/147
    return x


def retrofits(core, rng):
    # Measure terminal-command error. Keep existing taps for the two-switch follow-up.
    x = core.copy()
    a = links(x)
    free = iter(np.flatnonzero(a[:, 2] == 0))
    if not np.isin(a[:, :2], (3, 4)).any():
        a[next(free)] = (3, -1, R, 3.)
        a[next(free)] = (4, -2, R, 3.)
    k = next(free)
    original = links(core)
    for ix in np.flatnonzero((original[:, 2] == R) & ~np.isin(original[:, 0], (3, 4))):
        y = x.copy()
        links(y)[ix, 2] = RUN
        yield y
    pins = sorted((set(original[:, :2].ravel()) | {0, -1, -2, -4}) - {3, 4})
    for left, right in combinations(pins, 2):
        if right <= 0:
            continue
        y = x.copy()
        links(y)[k] = right, left, SAFE, rng.uniform(1.8, 4.5)
        yield y


def evaluate(task):
    step, block, u, policies = task
    rng = np.random.default_rng([SEED, step, block])
    stage = ('recovery', 'joint', 'joint', 'second')[step]
    trial = Stage(len(u))
    valid = np.array([valid_signal_paths(x) for x in u])
    # Preserve the pilot's extra settling weight on fixed-core recovery.
    # Joint children use cost() alone, so objectives are stage-specific.
    batch(SEED, 'AAAAA', stage, ARCH, step, u, policies, [], rng, trace=trial, valid=valid,
          trial=trial, retarget=False, cost=cost)
    rows = []
    for i, ((loss, hz, x, detector), score) in trial.results.items():
        if not in_band(hz):
            continue
        rows.append(dict(arm=stage, seed=SEED, channels=5, forms='AAAAA', arch=ARCH, step=step,
                         block=block, index=i, coordinates=encode(physical(x[None])[0]), policy=encode(detector),
                         misses=score[0], settling_us=score[2], visits=score[4], objective=loss,
                         **dict(zip(FIELDS, trial.metrics[i], strict=True))))
    return rows


def rank(r):
    return r['misses'], r['objective']


def parents(rows):
    best = {}
    for r in sorted(rows, key=rank):
        best.setdefault(topology(genes(r)), r)
    return list(best.values())[:6]


def joint(rows, rng):
    pool = parents(rows)
    for i in range(48):
        p = pool[i % len(pool)]
        x = genes(p)
        policy = np.fromstring(p['policy'], sep=' ')
        # Change switch resistance or a core value while breeding detector timing.
        if i % 4 == 0:
            a = links(x)
            a[a[:, 2] >= RUN, 3] += rng.normal(0., .25)
        for child in adjust(x, rng.choice([.002, .008, .025]), rng):
            yield child, policy


def confirm(r):
    # Rank shortlists on the training stimuli again at finer resolution, never the test panel.
    x = np.fromstring(r['coordinates'], sep=' ')
    policy = np.fromstring(r['policy'], sep=' ')
    misses = 0
    try:
        for corner, patterns in TRAIN:
            plant = system(r['forms'], ARCH, x, corner, r['trim'], 2.5)
            score, _, _ = trials(plant, corner, patterns, policy, 5, dead_us=DEAD_US, wired=True, strict=True)
            misses += score[0]
    except ERRORS:
        misses = 6
    return dict(r, fine_misses=misses)


def second(pick):
    rng = np.random.default_rng([SEED, 3])
    policy = np.fromstring(pick['policy'], sep=' ')
    return [(x, policy) for x in retrofits(genes(pick), rng)]


def screen(pool, step, candidates):
    u, policies = map(np.stack, zip(*candidates, strict=True))
    tasks = [(step, b, u[idx], policies[idx]) for b, idx in enumerate(np.array_split(np.arange(len(u)), 12))]
    rows = [r for group in pool.map(evaluate, tasks) for r in group]
    print(step, 'proposed, in-band replays, zero-miss', len(u), len(rows), sum(not r['misses'] for r in rows), flush=True)
    if not rows:
        raise ValueError(f'no in-band replays at step {step}')
    return rows


def search(core):
    rng = np.random.default_rng(SEED)
    history, picks = [], []
    with ProcessPoolExecutor(12) as pool:
        for step in range(4):
            if step == 0:
                candidates = [(x, np.array([0., 0., .2, .05, 10.])) for x in retrofits(core, rng)]
            elif step == 3:
                candidates = second(picks[-1])
            else:
                candidates = list(joint(history, rng))
            rows = screen(pool, step, candidates)
            history.extend(rows)
            if step != 1:
                group = [r for r in history if r['arm'] == rows[0]['arm']]
                finalists = list(pool.map(confirm, sorted(group, key=rank)[:8]))
                picks.append(min(finalists, key=lambda r: (r['misses']+r['fine_misses'], r['objective'])))
    return history, picks


def save(path, rows):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def timing(pick):
    """Exploratory timing-only follow-up. Select on training, not the missed panel cases."""
    from . import evolution_check as alternate

    x = np.fromstring(pick['coordinates'], sep=' ')
    base = np.fromstring(pick['policy'], sep=' ')
    options = [{'policy': encode(np.r_[base[:4], tau]), 'misses': 0, 'visits': 0, 'worst_us': 0.}
               for tau in (base[-1], 32., 24., 16., 12., 8., 4.)]
    for ns in (5., 2.5, 1.25):
        for corner, patterns in TRAIN:
            plant = system(pick['forms'], ARCH, x, corner, float(pick['trim']), ns)
            for row in options:
                policy = np.fromstring(row['policy'], sep=' ')
                score, _, _ = trials(plant, corner, patterns, policy, 5, dead_us=DEAD_US, wired=True, strict=True)
                row['misses'] += score[0]
                row['visits'] += score[4]
                row['worst_us'] = max(row['worst_us'], score[2])
    save(OUT.with_stem('handoff-timing'), options)
    winner = min(options, key=lambda r: (r['misses'], r['visits'], r['worst_us']))
    print('timing', winner, flush=True)
    tuned = dict(pick, arm='timed', policy=winner['policy'])
    run(partial(qualify, patterns=alternate.PATTERNS), [(tuned, c) for c in alternate.CORNERS],
        OUT.with_stem('handoff-alternate'), 12)

if __name__ == '__main__':
    multiprocessing.set_start_method('spawn')
    OUT.parent.mkdir(exist_ok=True)
    bare = source()
    history, picks = search(genes(bare))
    save(OUT, history)
    save(OUT.with_stem('handoff-picks'), picks)
    frozen = [bare, *picks]
    run(partial(qualify, patterns=PATTERNS), [(r, c) for r in frozen for c in CORNERS], OUT.with_stem('handoff-check'), 12)
    run(replay, frozen, OUT.with_stem('handoff-audio'), 3)
    timing(picks[-1])
