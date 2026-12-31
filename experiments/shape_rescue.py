"""Protected fixed-topology diagnostic. No live search parents or qualification changes."""
import argparse
import csv
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .challenge import delays, estimates, frequencies, in_band, modal
from .generation import run
from .graph import probes, screen_metrics
from .islands import Trial, switched
from .loaded import ARCH
from .parts import bounds
from .parts_plant import compile_net, links
from .shape_funnel import ANCHORS, draw_batch, paths, scan_delay, shapes, tasks
from .study import ERRORS, encode
from .study_plant import Corner

RESULTS = Path('runs/shape-rescue.csv')
# 20 kHz is the penultimate original anchor.
FREQ = np.r_[ANCHORS, 35e3, 65e3]


def flags(h):
    high, peak = shapes(h[:, :len(ANCHORS)])
    drops = 20*np.log10(abs(h[:, len(ANCHORS)-2, None]/h[:, -2:]))
    return high, high & peak, high & (drops[:, 0] >= 10) & (drops[:, 1] >= 28)


def extract(task):
    group, n, seed, _ = task
    with np.errstate(all='ignore'):
        x = draw_batch(task)
        if not len(x):
            return [], [], np.zeros(4, int)
        ids = np.arange(len(x))
        for safe in (False, True):
            if len(ids):
                p = modal('A'*n, ARCH, x[ids], 4., safe)[0]
                ids = ids[p.real.max(axis=1) < 0]
        if not len(ids):
            return [], [], np.zeros(4, int)
        h = paths(*compile_net(n, x[ids], Corner(4.), False, loaded=True), FREQ)[:, :, 0, 0]
        high, peak, steep = flags(h)
        assert not (peak & steep).any()

    def select(mask):
        return [(group, seed, i, encode(x[i])) for i in ids[mask]]

    return select(peak), select(steep), np.array([len(ids), high.sum(), peak.sum(), steep.sum()])


def starts(rolloff):
    with ProcessPoolExecutor(8) as pool:
        peaks, steep, counts = zip(*pool.map(extract, tasks()), strict=True)
    assert np.sum(counts, axis=0).tolist() == [46788, 3704, 65, 20]
    return [r for batch in (steep if rolloff else peaks) for r in batch]


TARGETS = np.array([500., 477.5, 522.5, 455., 545.])*1e3
STEPS = 16
WIDTH = 16


def evaluate(x, rolloff=False):
    """Physical coordinates throughout; only the fitted delay changes in place."""
    f = 'A'*int(x[0, -1])
    ids = np.arange(len(x))
    for safe in (False, True):
        if len(ids):
            p = modal(f, ARCH, x[ids], 4., safe)[0]
            ids = ids[p.real.max(axis=1) < 0]
    stage = np.full(len(x), -1)
    merit = np.full(len(x), -np.inf)
    high = np.zeros(len(x), bool)
    both = high.copy()
    if len(ids):
        h = paths(*compile_net(len(f), x[ids], Corner(4.), False, loaded=True), FREQ)[:, :, 0, 0]
        high[ids], peak, steep = flags(h)
        both[ids] = steep if rolloff else peak
        stage[ids], delay, merit[ids] = scan_delay(*modal(f, ARCH, x[ids], 4., False), TARGETS)
        roots = np.isfinite(delay)
        x[ids[roots], -3] = (delay[roots]*1e9-53)/89
    ids = np.flatnonzero(stage == 4)
    if len(ids):
        hz = frequencies(f, ARCH, x[ids], False)
        ok = hz.min(axis=1) > 0
        ids, hz = ids[ok], hz[ok]
        stage[ids] = 5
        safe = frequencies(f, ARCH, x[ids], True)
        ok = safe.min(axis=1) > 0
        stage[ids[ok]] = 6
        ids = ids[ok & in_band(hz)]
        stage[ids] = 7
    if len(ids):
        m = screen_metrics(f, ARCH, x[ids], 'rescue', 'values')
        Trial().refine(f, ARCH, x, ids, m)
        ok = np.isfinite(m).all(axis=1)
        stage[ids[ok]], merit[ids[ok]] = 8, -m[ok, 0]
    return stage, merit, high, both


def perturb(center, rng):
    # Antithetic joint perturbations of populated parts and the two LC coordinates.
    a = links(center)
    active = np.flatnonzero(a[:, 2])
    cols = np.r_[0, 1, 5+4*active]
    low, high = bounds(a[active])
    sigma = rng.choice([.025, .10, .30, .60], (WIDTH//2, 1))
    dx = sigma*rng.standard_normal((WIDTH//2, len(cols)))
    dx[:, :2] *= .4
    x = np.tile(center, (WIDTH, 1))
    x[:, cols] = np.clip(center[cols]+np.vstack([dx, -dx]), np.r_[0., 0., low], np.r_[1., 1., high])
    return x


def develop(task):
    index, (group, seed, row, coords), guided, protect, rolloff = task
    rng = np.random.default_rng([18001, index])
    center = np.fromstring(coords, sep=' ')
    key = (-2, -np.inf)
    records = {}
    with np.errstate(all='ignore'):
        for step in range(STEPS+1):
            x = perturb(center, rng) if step else center.copy()[None]
            stage, merit, high, both = evaluate(x, rolloff)
            if not step:
                assert both[0] and (rolloff or stage[0] < 3)
            for niche, mask in [('any', stage >= 0), ('contrast', high), ('both', both)]:
                ids = np.flatnonzero(mask)
                if not len(ids):
                    continue
                j = max(ids, key=lambda i: (stage[i], merit[i]))
                score = (stage[j], merit[j])
                if niche not in records or score > records[niche][0]:
                    records[niche] = score, step, x[j]
                if niche == ('both' if protect else 'any'):
                    if not guided:
                        j = ids[stage[ids].argmax()]
                    rank = (stage[j], merit[j] if guided else 0.)
                    if rank > key:
                        center, key = x[j], rank
    return [{'index': index, 'group': group, 'seed': seed, 'row': row, 'guided': int(guided), 'protect': int(protect),
             'niche': niche, 'stage': score[0], 'merit': score[1], 'step': step, 'coordinates': encode(y)}
            for niche, (score, step, y) in records.items()]


def recheck(row, rolloff):
    """Preserve components; compare fitted delay with every integer ns in bounds."""
    x = np.tile(np.fromstring(row['coordinates'], sep=' '), (149, 1))
    f = 'A'*int(x[0, -1])
    x[1:, -3] = np.arange(148)/89
    h = paths(*compile_net(len(f), x[:1], Corner(4.), False, loaded=True), FREQ)[:, :, 0, 0]
    high, peak, steep = flags(h)
    assert high[0]
    both = (steep if rolloff else peak)[0]
    hz = frequencies(f, ARCH, x, False)
    normal = hz.min(axis=1) > 0
    safe = np.zeros(len(x), bool)
    safe[normal] = frequencies(f, ARCH, x[normal], True).min(axis=1) > 0
    band = safe & in_band(hz)
    if band.any():
        y = x[band]
        m = screen_metrics(f, ARCH, y, 'rescue', 'delay')
        trial = Trial()
        trial.refine(f, ARCH, y, np.arange(len(y)), m)
        abc, _, gain, *_ = estimates(f, ARCH, y)
        losses = {}
        compile_net(len(f), y, Corner(4.), False, loaded=True, losses=losses)
        probes(abc, gain, delays(y), losses=losses)
        print('index', row['index'], 'ns', np.round(1e9*delays(y), 2), 'finite', np.isfinite(m[:, 0]).sum(),
              'min loss fraction', losses['fraction'].min(), 'tracking', m[:, 6].min(), 'trim', m[:, 8].min())
        for i in np.flatnonzero((m[:, 6] <= .01) & (m[:, 7] <= 10) & (m[:, 8] >= .5) & (m[:, 8] <= 2)):
            try:
                tones = switched(f, ARCH, y[i], m[i, 8], np.ones(3, bool))
                print('diagnostic tones', delays(y[i])*1e9, np.round(tones, 2))
            except ERRORS:
                print('unresolved tones', delays(y[i])*1e9)
    return row['index'], both, normal.any(), safe.any(), band.any()


def diagnose(row):
    """Check the exceptional RUN survivor without treating it as qualified."""
    from dataclasses import replace

    from .evolution_check import DEAD_US, GRIDS_NS, PATTERNS
    from .islands import SCAN
    from .study import BASE
    from .study_plant import model, system, trials

    x = np.fromstring(row['coordinates'], sep=' ')
    f = 'A'*int(x[-1])
    m = screen_metrics(f, ARCH, x[None], 'diagnostic', 'RUN')
    Trial().refine(f, ARCH, x[None], np.array([0]), m)
    trim = m[0, -1]
    print('RUN survivor', row['index'], 'mΩ / dB', m[0, 4:6])
    print('switched bridge tones', switched(f, ARCH, x, trim, np.ones(3, bool)))
    for safe in (False, True):
        for load in (4., 8., np.inf):
            amp = model(f, ARCH, x, Corner(load), safe, trim)
            sol = amp.loop.solve([.5], options=replace(SCAN, harmonics=1500, frequency_points=500))
            print('SAFE' if safe else 'RUN', load, 'stable kHz',
                  [round(b.refined_frequency_hz.item()/1e3, 2) for b in sol.branches if b.stable.item()])
    for ns in GRIDS_NS:
        plant = system(f, ARCH, x, Corner(4.), trim, ns)
        _, values, ok = trials(plant, Corner(4.), PATTERNS, BASE, len(f), dead_us=DEAD_US, wired=True, strict=True)
        print(ns, 'ns', ok, 'normal / carrier MHz / gap µs', values[:, 7:10])


def report(path, rolloff):
    with path.open() as file:
        rows = list(csv.DictReader(file))
    size = 20 if rolloff else 65
    assert len(rows) == size*12
    for niche in ('any', 'contrast', 'both'):
        stages = []
        for protect in '01':
            for guided in '01':
                a = {int(r['index']): int(r['stage']) for r in rows if r['niche'] == niche
                     and r['protect'] == protect and r['guided'] == guided}
                stages.append([a[i] for i in range(size)])
        print(niche, 'rows: stage, guided, protected stage, protected guided, union')
        for stage in [*stages, np.max(stages, axis=0)]:
            print((np.array(stage)[:, None] >= np.arange(1, 9)).sum(axis=0))
    if rolloff:
        for row in rows:
            if row['niche'] == 'both' and int(row['stage']) >= 5:
                diagnose(row)
    saved = {r['coordinates']: r for r in rows if r['niche'] != 'any' and int(r['stage']) >= 4}
    with np.errstate(all='ignore'):
        checks = [recheck(r, rolloff) for r in saved.values()]
    for label, subset in [('contrast', checks), ('both', [c for c in checks if c[1]])]:
        print('delay scan', label, len(subset), 'circuits; distinct starts, RUN, SAFE, band:',
              len({c[0] for c in subset}), *[len({c[0] for c in subset if c[j]}) for j in (2, 3, 4)])


if __name__ == '__main__':
    multiprocessing.set_start_method('spawn')
    parser = argparse.ArgumentParser()
    parser.add_argument('--rolloff', action='store_true')
    parser.add_argument('--report', action='store_true')
    args = parser.parse_args()
    path = RESULTS.with_name('shape-rolloff.csv') if args.rolloff else RESULTS
    if not args.report:
        cases = [(i, row, g, p, args.rolloff) for i, row in enumerate(starts(args.rolloff))
                 for g in (False, True) for p in (False, True)]
        run(develop, cases, path, 8)
    elif not path.exists():
        path = Path(__file__).with_name('data')/path.name
    report(path, args.rolloff)
