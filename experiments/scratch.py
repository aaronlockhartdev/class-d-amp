"""Independent component populations. No archive, starting circuit or migration."""
import argparse
import csv
import multiprocessing
from pathlib import Path

from .generation import run
from .parts import ARCH, mutate, pack, search
from .parts_plant import PINS, RUN, SAFE, C, R
from .study import BASE

SEEDS = range(11001, 11033)
STEPS, DRAWS = 128, 64
OUT = Path('runs/scratch.csv')


def draw(n, rng, *, discovery=False):
    """Random DC wiring with a bias toward local negative feedback and unity tracking."""
    parts = []
    outputs = list(range(-5, -5-n, -1))
    sources = [0, -1, -2, -3, -4, *outputs]

    def tap(options, bias, probability):
        return rng.choice(bias if rng.random() < probability else options)

    def feed(pin, src, lo, hi):
        if not discovery and rng.random() < .17:
            parts.append((pin, src, RUN, rng.uniform(lo, hi)))
            parts.append((pin, rng.choice(sources), SAFE, rng.uniform(lo, hi)))
        else:
            parts.append((pin, src, R, rng.uniform(lo, hi)))

    for pin in range(1, 3 if discovery else 5):
        src = tap(sources, outputs+[-1], .8) if pin % 2 else tap(sources, [-2], .74)
        feed(pin, src, 2.35, 3.3)

    junctions = list(range(5, PINS+1))
    for j, y in enumerate(outputs):
        plus, minus = PINS+2*j+1, PINS+2*j+2
        others = [s for s in outputs if s != y]
        feed(plus, tap(sources, [-1]*len(others)+others, .9), 2.7, 4.25)
        # No stage order: another output can be on either side of this amplifier.
        feedback = tap(sources, [y], .94)
        parts.append((minus, feedback, R, rng.uniform(3.4, 4.85)))
        if not discovery and rng.random() < .55:
            parts.append((minus, tap(sources, [y], .75), SAFE, rng.uniform(2., 4.6)))
        if rng.random() < .58:
            parts.append((minus, tap(sources, [y], .8), C, rng.uniform(-11.5, -8.35)))
        if rng.random() < .88:
            node = minus if rng.random() < .9 else plus
            if rng.random() < .45:
                junction = junctions.pop()
                parts.append((node, junction, C, rng.uniform(-11.5, -8.35)))
                node = junction
            parts.append((node, tap(sources, [-2], .78), R, rng.uniform(3., 4.4)))
    u = pack(n, parts, rng.random(7))
    for _ in range(rng.integers(4)):
        u = mutate(u, rng, discovery=discovery)
    return u


def evolve(seed):
    return search((seed, 'fresh', None, BASE), draw=draw, steps=STEPS, draws=DRAWS)


def remaining(path):
    """Only resume at a complete seed boundary, without loading any parents."""
    count = 0
    with path.open(newline='') as file:
        for r in csv.DictReader(file):
            i, step = divmod(count, STEPS)
            if (i >= len(SEEDS) or int(r['seed']) != SEEDS[i] or int(r['step']) != step
                    or r['arm'] != 'fresh' or r['arch'] != ARCH or int(r['draws']) != DRAWS
                    or r.get('changed') is None):
                raise ValueError('invalid scratch checkpoint')
            count += 1
    if count % STEPS:
        raise ValueError('partial seed in scratch checkpoint')
    return SEEDS[count//STEPS:]


if __name__ == '__main__':
    multiprocessing.set_start_method('spawn')
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    seeds = remaining(OUT) if args.resume else SEEDS
    if seeds:
        print('Running seeds', seeds[0], 'through', seeds[-1], flush=True)
        run(evolve, seeds, OUT, 14, append=args.resume)
