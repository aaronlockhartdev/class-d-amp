"""Do additional stable idle cycles predict nominal clipping failures?"""
import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from socd._files import output
from socd.opt.benchmark import _csv

from .global_pilot import envelope
from .pilot_validation import OPTIONS, measure, read
from .representations import space
from .speakers import SCREEN


def probe(row):
    row = dict(row, order=int(row['order']))
    plant = envelope()[0][0]
    model = space(row['order'], row['family'])
    amp = model.amplifier(json.loads(row['coordinates']), plant)
    result = measure((row, plant))
    observed = [result[k] for k in ('clip_positive', 'clip_negative')]
    assert set(observed) <= {'timeout', 'recovered'}
    record = {'design': row['design'], 'tracking': result['status'], 'clips': observed.count('recovered')}
    for key, low in [('normal', 60e3), ('wide', 1e3)]:
        opts = replace(OPTIONS, frequency_range_hz=(low, 1e6), frequency_points=512, harmonics=1500)
        modes = amp.loop.solve(options=opts).branches
        stable = sorted(b.refined_frequency_hz.item() for b in modes if b.stable.item())
        assert any(400e3 <= f <= 650e3 for f in stable)
        record[key] = len(stable)-1
        record[key+'_min_hz'] = min(stable)
    coarse = amp.loop.solve(options=replace(SCREEN, frequency_range_hz=(1e3, 1e6)))
    record['coarse'] = sum(bool(b.stable.item()) for b in coarse.branches)-1
    return record


def capture(row):
    """Identify the mode reached after each nominal overload, not just a timeout."""
    amp = space(row['order'], row['family']).amplifier(json.loads(row['coordinates']), envelope()[0][0])
    opts = replace(OPTIONS, frequency_range_hz=(1e3, 1e6), frequency_points=512, harmonics=1500)
    points = amp.solve(0., options=opts)
    target = min(points.points, key=lambda p: abs(p.frequency_hz-500e3))
    assert target.stable and 400e3 <= target.frequency_hz <= 650e3
    result = {'design': row['design'], 'target_hz': target.frequency_hz, 'unresolved': points.unresolved}
    for name, sign in [('positive', 1), ('negative', -1)]:
        clip = [(0., 0.), (.5e-3, sign*2.), (.001, 0.)]
        trace = amp.transient(.003, input_voltage=clip, initial=target, options=opts)
        end = points.classify(trace, target_frequency_hz=500e3)
        result[name] = end.outcome.name
        result[name+'_hz'] = end.point.frequency_hz if end.point else None
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    rows = read(Path(__file__).parent/'data/global-pilot.csv')
    with output(args.out, force=args.force) as temp, ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(probe, rows))
        _csv(temp, results)
    print(f'Saved {args.out}')
    for key in ('normal', 'wide', 'coarse'):
        print(key, Counter((r[key] > 0, r['clips']) for r in results if r['tracking'] == 'ok'))
