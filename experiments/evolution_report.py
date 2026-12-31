"""Compare matched seeds, keeping failures and reporting training separately from qualification."""
import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from .evolution import ARMS, DRAWS, OUT, SEEDS, STEPS, remaining
from .evolution_check import CORNERS, LOTS, freeze
from .graph_report import corners, key, validated
from .parts import topology
from .parts_report import unused


def median(values):
    return round(float(np.median(values)), 3) if values else '-'


def compare(scores, seeds):
    for arm in ARMS[1:]:
        pairs = [(scores.get(('control', s)), scores.get((arm, s))) for s in seeds]
        gains = [a-b for a, b in pairs if a is not None and b is not None]
        print(arm, 'wins/ties/paired, median dB gain vs control:', sum(g > 0 for g in gains),
              sum(g == 0 for g in gains), len(gains), median(gains), 'arm-only/control-only:',
              sum(a is None and b is not None for a, b in pairs), sum(a is not None and b is None for a, b in pairs))


def training(rows, seeds, steps=STEPS):
    scores = {}
    for arm in ARMS:
        group = [r for r in rows if r['arm'] == arm and int(r['seed']) in seeds]
        if len(group) != len(seeds)*steps:
            raise ValueError('missing matched batches')
        rates, diversity = [], []
        ops, passed = Counter(), Counter()
        for s in seeds:
            run = [r for r in group if int(r['seed']) == s]
            cutoff = steps//4
            losses = [float(r['loss']) for r in run if r['loss']]
            early = [float(r['loss']) for r in run[:cutoff] if r['loss']]
            if losses:
                scores[arm, s] = min(losses)
            if early:
                rates.append(3600*(min(early)-min(losses))/sum(float(r['cpu_s']) for r in run[cutoff:]))
            diversity.append(np.mean([float(r['diversity']) for r in run]))
            parents = set()
            for step, r in enumerate(run):
                trials = r['lineage'].split()
                if len(trials) != DRAWS or int(r['step']) != step:
                    raise ValueError('incomplete lineage')
                eligible = set(parents)
                successes = set()
                for i, trial in enumerate(trials):
                    first, second, op, status = trial.split(':')
                    if {first, second}-{'-'}-parents:
                        raise ValueError('unknown parent')
                    uid = str(step*DRAWS+i)
                    if status == '0':
                        successes.add(uid)
                    if status == '0' or (status == '1' and arm == 'combined'):
                        eligible.add(uid)
                    ops[op] += 1
                    passed[op] += int(status == '0')
                parents = set(r['parents'].split())
                if not parents <= eligible or len(parents) > 6 or len(successes) != int(r['passed']):
                    raise ValueError('invalid survivor pool')
                if bool(r['loss']) != bool(r['winner']) or (r['winner'] and r['winner'] not in successes):
                    raise ValueError('invalid batch winner')
        values = [v for (a, _), v in scores.items() if a == arm]
        print(arm, 'survivors/starts, best/median loss, median diversity, CPU h:', len(values), len(seeds),
              round(min(values), 3) if values else '-', median(values), median(diversity),
              round(sum(float(r['cpu_s']) for r in group)/3600, 3))
        print('  median improvement dB/CPU h after first quarter (n):', median(rates), len(rates))
        print('  zero-miss/draws:', ' '.join(f'{op}={passed[op]}/{total}' for op, total in sorted(ops.items())))
    compare(scores, seeds)


def measured_loss(audio, nominal):
    gaps = [float(audio['bridge50'])+110, float(audio['bridge84'])+100, float(audio['bridge_imd'])+115,
            20*np.log10(float(nominal['mohm'])/3), 60-float(nominal['reject_db'])]
    if not np.isfinite(gaps).all():
        raise ValueError('nonfinite measured score')
    return max(gaps)+.1*np.mean(gaps), max(gaps) <= 0


def qualification(path):
    picks = {key(r): r for r in freeze(path)}
    if not picks:
        print('No finalists in any arm')
        return
    panel = [(c.ohms, c.henry, c.scale, c.lot) for c in CORNERS]
    checks = validated(path.with_stem('evolution-check'), {(k, c): r for k, r in picks.items() for c in panel},
                       lambda r: (key(r), corners(r)))
    lots = validated(path.with_stem('evolution-lots'), {(k, l): r for k, r in picks.items() for l in LOTS},
                     lambda r: (key(r), int(r['lot'])))
    audio = validated(path.with_stem('evolution-audio'), picks, key)
    scores = {}
    for arm in ARMS:
        group = [k for k in picks if k[0] == arm]
        passed = hits = 0
        yields, parts, amps = [], [], []
        print(arm, 'seed amps parts cases base headroom qualified lots/64 | measured loss, bridge50/84/IMD,'
              ' fixed50/84/IMD, mOhm, dB')
        for k in group:
            a, nominal = audio[k], lots[k, 0]
            x = np.fromstring(picks[k]['coordinates'], sep=' ')
            amps.append(int(x[-1])-len(unused(x)))
            parts.append(len(topology(x)))
            rows = [checks[k, c] for c in panel]
            base = all(int(t['complete']) for t in rows) and a['status'] == 'ok' and nominal['status'] == 'ok'
            passed += base
            clear = all(int(t['headroom']) for t in rows)
            ok = base and clear
            yields.append(sum(t['status'] == 'ok' and 450e3 <= float(t['hz']) <= 550e3
                              for t in (lots[k, l] for l in LOTS if l)))
            loss = '-'
            if ok:
                score, hit = measured_loss(a, nominal)
                scores[arm, int(k[1])] = score
                hits += int(hit)
                loss = round(score, 3)
            print(' ', k[1], amps[-1], parts[-1], sum(int(t['passes']) for t in rows), int(base), int(clear),
                  int(ok), yields[-1], '|', loss,
                  *(round(float(a[p+j] or 'nan'), 2) for p in ('bridge', 'fixed') for j in ('50', '84', '_imd')),
                  *(round(float(nominal[j] or 'nan'), 2) for j in ('mohm', 'reject_db')))
        good = [(v, s) for (a, s), v in scores.items() if a == arm]
        print('  starts/frozen/base/qualified/all targets:', len(SEEDS), len(group), passed, len(good), hits,
              'best seed, median qualified loss:', min(good)[1] if good else '-', median([v for v, _ in good]))
        print('  median amps/parts/lots passing among frozen:', median(amps), median(parts), median(yields))
    compare(scores, SEEDS)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('path', type=Path, nargs='?', default=OUT)
    parser.add_argument('--training', action='store_true', help='only complete four-arm blocks, no validation claim')
    args = parser.parse_args()
    pending = remaining(args.path)
    seeds = [s for s in SEEDS if not any(t == s for t, _ in pending)]
    if pending and not args.training:
        raise ValueError('incomplete comparison')
    with args.path.open() as file:
        training(list(csv.DictReader(file)), seeds)
    if not args.training:
        qualification(args.path)
