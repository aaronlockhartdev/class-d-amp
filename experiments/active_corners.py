"""Recheck frozen circuits without retuning at ±5% propagation delay."""
import argparse
import multiprocessing
from pathlib import Path

from .active_check import verify, winners
from .generation import run


def corners(path):
    for r, label in winners(path):
        if label in ('3354-standard', '3353-rated'):
            for percent in ((95, 100, 105) if path.stem == 'guard-rc' else (95, 105)):
                yield dict(r, delay=float(r['delay'])*percent/100), f'{label}-{percent}'


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', type=Path, default=Path('runs'))
    parser.add_argument('--guard', action='store_true')
    args = parser.parse_args()
    multiprocessing.set_start_method('spawn')
    source, out = ('guard-rc', 'guard-corners') if args.guard else ('polish-rc', 'active-corners')
    run(verify, corners(args.folder/f'{source}.csv'), args.folder/f'{out}.csv', 6)
