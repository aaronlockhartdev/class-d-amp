"""Nominal RUN transfer functions, not a phase-margin or qualification test."""
import csv
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np

from socd.sim import Amplifier

from .challenge import CENTER
from .generation_check import OPTIONS
from .loaded import ARCH, ARMS, ISLANDS, SEEDS, STRUCTURED
from .loaded_check import freeze
from .loaded_diagnosis import DATA, circuit, history
from .reference_loops import (
    AES_FIRST,
    AES_SECOND,
    NCORE,
    figure2,
    fixture_loop,
    philips_ucd,
    reconstructed,
)
from .shape_funnel import ANCHORS, paths, shapes
from .study_plant import Corner

F = np.unique(np.r_[np.geomspace(1e3, 1e6, 3001), ANCHORS, 35e3, 65e3, 100e3, 200e3])
IDX = np.searchsorted(F, ANCHORS)
PLOTS = DATA.parent/'plots'


def db(x):
    return 20*np.log10(abs(x))


def fixtures():
    yield 'AES Fig. 2', fixture_loop(*(p.coef for p in figure2(4.)), 160e-9)
    yield 'Philips UcD', fixture_loop(*philips_ucd())
    for name, params in [('AES first fit', AES_FIRST), ('AES second fit', AES_SECOND), ('Ncore fit', NCORE)]:
        yield name, fixture_loop(*reconstructed(params))


def curves():
    options = replace(OPTIONS, harmonics=1500)
    for name, loop in fixtures():
        branches = loop.solve([.5], options=options).branches
        branch = min(branches, key=lambda b: abs(b.refined_frequency_hz.item()-CENTER))
        yield name, name, branch, loop.response(F), None
    for r in history():
        if r['arm'] == 'restored':
            yield network('Restored '+r['seed'], r, options)
    for source in (ISLANDS, STRUCTURED):
        for r in freeze(DATA/source.name, arms=ARMS, seeds=SEEDS, arch=ARCH):
            yield network(source.stem, r, options)


def network(group, r, options):
    (a, b, c), _, delay = circuit(r, Corner(4.))
    amp = Amplifier(a[0], b[0], c[:, :-2], c[:, -2:], delay)
    branch, = amp.at_idle(target_frequency_hz=CENTER, options=options).branches
    m = paths(a, b, c, F)[0]
    g = m[:, 0, 0]*np.exp(-2j*np.pi*F*delay)
    # This ratio includes every feedback tap. It is not an isolated compensator.
    ratio = m[:, 0, 0]/m[:, 1, 0]
    return group, f"{r['arm']} {r['seed']}", branch, g, (m[:, 1, 0], ratio)


def analyze():
    groups, rows = {}, []
    for group, name, branch, g, decomposition in curves():
        fs = branch.refined_frequency_hz.item()
        gain = branch.dc_gain.item()
        assert gain > 0
        magnitude = db(g*gain)
        phase = np.rad2deg(np.unwrap(np.angle(g)))
        high, peak = shapes(g[None, IDX])
        row = {'group': group, 'design': name, 'idle_khz': fs/1e3, 'contrast_db': min(magnitude[IDX[0]],
               magnitude[IDX[-2]])-magnitude[IDX[-1]], 'high': int(high[0]), 'peak': int(peak[0])}
        for khz in (1, 14, 20, 35, 65, 100, 200, 500):
            i = np.searchsorted(F, khz*1e3)
            row[f'L_{khz}k_db'], row[f'phase_{khz}k_deg'] = magnitude[i], phase[i]
        i = np.argmax(magnitude[F <= 20e3])
        row.update(audio_peak_khz=F[i]/1e3, peak_rise_db=magnitude[i]-magnitude[0])
        curves_db = [magnitude, phase]
        if decomposition:
            for label, response in zip(('plant', 'ratio'), decomposition, strict=True):
                d = db(response)
                curves_db.append(d-d[IDX[-1]])
                row[label+'_1k_500k_db'] = d[0]-d[IDX[-1]]
                row[label+'_20k_500k_db'] = d[IDX[-2]]-d[IDX[-1]]
        # Standard deviation of dB differences = RMS after fitting a constant offset.
        if decomposition:
            for ref, group_curves in groups.items():
                if ref in ('islands', 'structured') or ref.startswith('Restored'):
                    continue
                row[ref+'_rms_db'] = np.std(magnitude-group_curves[0][0])
        rows.append(row)
        groups.setdefault(group, []).append(curves_db)
    return rows, {name: np.stack(v) for name, v in groups.items()}


def style(ax, title, unit):
    ax.set_xscale('log')
    ax.set_xlim(1, 1000)
    ticks = [1, 5, 10, 20, 50, 100, 200, 500, 1000]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.axvspan(1, 20, color='#f4f6ed', zorder=-3)
    ax.axvspan(450, 550, color='#edeef4', zorder=-3)
    ax.grid(alpha=.24)
    ax.set_title(title, loc='left', fontsize=11, weight='bold')
    ax.set_ylabel(unit)
    ax.spines[['right', 'top']].set_visible(False)


def envelope(ax, groups, j):
    y = groups['structured'][:, j]
    ax.fill_between(F/1e3, y.min(0), y.max(0), color='#64839d', alpha=.23, label='Structured range')
    ax.plot(F/1e3, np.median(y, axis=0), color='#20374a', lw=2.4, label='Structured median')
    ax.plot(F/1e3, np.median(groups['islands'][:, j], axis=0), color='#4ea3bd', ls='--', lw=1.6, label='Islands median')


def plot(groups):
    plt.rcParams.update({'font.size': 9, 'axes.labelcolor': '#243848', 'text.color': '#243848'})
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.8), layout='constrained', sharex=True, sharey='row')
    panels = [('Component references', ['AES Fig. 2', 'Philips UcD']),
              ('Higher-order plot fits', ['AES first fit', 'AES second fit', 'Ncore fit'])]
    for col, (title, labels) in enumerate(panels):
        for j, ax in enumerate(axes[:, col]):
            style(ax, title if not j else '', 'Idle return ratio (dB)' if not j else 'Fundamental phase (°)')
            envelope(ax, groups, j)
            for name, color in zip(labels, ['#d25d23', '#8c56ae', '#01836c'], strict=False):
                ax.plot(F/1e3, groups[name][0, j], color=color, lw=1.7, label=name)
            if not j:
                ax.legend(frameon=False, ncol=2, fontsize=8, loc='upper right')
                ax.set_ylim(-23, 90)
            else:
                ax.set_xlabel('Frequency (kHz)')
    fig.suptitle('Feedback from bridge to comparator  •  native delays and idle modes', fontsize=14, weight='bold')
    fig.savefig(PLOTS/'transfer-references.png', dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout='constrained', sharex=True)
    for j, (ax, title, unit) in enumerate(zip(axes.flat, ['Idle return ratio', 'Fundamental phase including delay',
            'Bridge → terminal, relative to 500 kHz', 'Comparator / terminal, relative to 500 kHz'],
            ['dB', 'degrees', 'dB', 'dB'], strict=True)):
        style(ax, title, unit)
        envelope(ax, groups, j)
        for name, color in [('Restored 11023', '#a45080'), ('Restored 11028', '#c75a13')]:
            ax.plot(F/1e3, groups[name][0, j], color=color, lw=1.7, label=name)
        if j == 0:
            ax.legend(frameon=False, loc='upper right', fontsize=8)
        if j >= 2:
            ax.set_xlabel('Frequency (kHz)')
    fig.suptitle('Loaded 4 Ω models  •  where the extra audio gain comes from', fontsize=14, weight='bold')
    fig.savefig(PLOTS/'transfer-decomposition.png', dpi=160)
    plt.close(fig)


def plot_rescue(groups):
    with (DATA/'shape-rolloff.csv').open() as file:
        row, = (r for r in csv.DictReader(file) if r['niche'] == 'both' and int(r['stage']) >= 5)
    # The command is held at zero, so trim does not enter either feedback path.
    row.update(forms='A'*int(np.fromstring(row['coordinates'], sep=' ')[-1]), arch=ARCH,
               trim='1', arm='rescue', seed=row['index'])
    _, _, branch, g, _ = network('rescue', row, replace(OPTIONS, harmonics=1500))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), layout='constrained')
    for j, ax in enumerate(axes):
        style(ax, 'Return ratio on the intended branch' if not j else 'Fundamental phase including delay',
              'dB' if not j else 'degrees')
        for name, color in [('structured', '#20374a'), ('Ncore fit', '#01836c'), ('Restored 11023', '#a45080')]:
            ax.plot(F/1e3, np.median(groups[name][:, j], axis=0), color=color, lw=1.6,
                    label='Structured median' if name == 'structured' else name)
        y = np.rad2deg(np.unwrap(np.angle(g))) if j else db(g*branch.dc_gain.item())
        ax.plot(F/1e3, y, color='#d25d23', lw=2.3, label='Rolloff 19')
        ax.set_xlabel('Frequency (kHz)')
    axes[0].legend(frameon=False, loc='upper right')
    fig.suptitle('Rolloff 19  •  high gain on the 500 kHz branch, but a second stable cycle at 11.57 kHz',
                 fontsize=13, weight='bold')
    fig.savefig(PLOTS/'transfer-rescue.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    rows, groups = analyze()
    with (DATA/'transfer-shapes.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[-1].keys())
        writer.writeheader()
        writer.writerows(rows)
    plot(groups)
    plot_rescue(groups)
