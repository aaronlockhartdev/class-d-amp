"""Compare the seeded Sobol screen with the reference models."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from experiments.reference_loops import (
    AES_FIRST,
    AES_SECOND,
    NCORE,
    figure2,
    fixture_loop,
    philips_ucd,
    reconstructed,
)
from socd._files import output as artifact
from socd._files import run_directory
from socd.opt import DEFAULT_OPTIONS, Problem, Requirements, Space

# Reproduce the original all-duty stability comparison.
BASELINE = Requirements(stability_duty_range=(.05, .95))
FREQ = np.r_[np.geomspace(20, 20_000, 2001), np.geomspace(20_000, 1e6, 1001)[1:]]
AUDIO = FREQ <= 20_000
COLORS = ("#0058ab", "#cb5100", "#833399", "#00866c", "#343647", "#a87600", "#778596")


def population(family):
    """Rank passing rows by their minimum audio loop gain, including the resolution retries."""
    best, responses, scores = -np.inf, [], []
    for order in range(3, 13):
        space = Space(order, family)
        x = space.sobol(7, seed=229)
        problem = Problem(space, requirements=BASELINE)
        result = problem.evaluate(x)
        ok, gain = result.feasible, result.objectives["audio_gain_db"]
        retry = result.retry
        if retry.any():
            fine = problem.evaluate(x[retry], options=replace(DEFAULT_OPTIONS, harmonics=1000))
            ok[retry] = fine.feasible
            gain[retry] = fine.objectives["audio_gain_db"]
        if not ok.any():
            continue
        responses.append(space.decode(x[ok]).response(FREQ))
        scores.append((order, gain[ok]))
        i = np.argmax(np.where(ok, gain, -np.inf))
        if gain[i] > best:
            best = gain[i]
            winner = (f"{family.title()} · order {order} · #{i}", space.decode(x[i:i+1]))
    if not scores:
        raise ValueError(f"no passing {family} candidates")
    return winner, np.vstack(responses), scores


def analyze(label, loop):
    result = loop.characterize(target_frequency_hz=500e3, audio_points=2048,
                               options=replace(DEFAULT_OPTIONS, harmonics=1500))
    if not (result.full_duty_coverage and result.converged):
        raise ValueError(f"unresolved sweep: {label}")
    sweep = result.sweep
    duty, gain = sweep.duties.ravel(), sweep.dc_gain.ravel()
    response = loop.response(FREQ).ravel()
    idle = 20*np.log10(abs(response[AUDIO])*gain[duty == .5].item())
    floor = 20*np.log10(abs(response[AUDIO]).min()*gain)
    np.testing.assert_allclose(floor.min(), result.min_audio_loop_gain_db, atol=.001)
    print(f"{label:28} {np.asarray(result.idle_frequency_hz).item()/1000:6.1f} kHz  "
          f"{idle.min():6.2f}  {idle[-1]:6.2f}  {floor.min():6.2f}  {sweep.spectral_radius.max():6.3f}")
    return response, idle, duty, floor, sweep.stable.ravel()


def figure(title, subtitle):
    fig, axes = plt.subplots(2, figsize=(11, 8))
    fig.subplots_adjust(left=.09, right=.97, top=.79, bottom=.105, hspace=.39)
    fig.text(.09, .944, title, fontsize=19, weight="bold", color="#142b44")
    fig.text(.09, .905, subtitle, fontsize=11, color="#425b71")
    for ax in axes:
        ax.grid(color="#dce3eb", linewidth=.65)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6, colors="#354d65")
        ax.spines[:].set_visible(False)
    return fig, axes


def finish(out, fig, name, note):
    fig.legend(*fig.axes[0].get_legend_handles_labels(), ncol=4, loc="upper left", frameon=False,
               bbox_to_anchor=(.08, .895), columnspacing=1.8, handlelength=3)
    fig.text(.09, .018, note, color="#425b71", fontsize=9)
    with artifact(out / f"{name}.png", force=True) as temp:
        fig.savefig(temp, dpi=150)
    plt.close(fig)


def by_order(out, populations, references):
    fig, ax = plt.subplots(figsize=(11, 5.8))
    fig.subplots_adjust(left=.09, right=.80, top=.78, bottom=.17)
    fig.text(.09, .91, "Minimum loop gain by total order", fontsize=19, weight="bold", color="#142b44")
    fig.text(.09, .85, "One dot per passing design. Diamonds mark the best screen result per order and family.",
             fontsize=11, color="#425b71")
    for j, ((label, _), _, scores) in enumerate(populations):
        for order, db in scores:
            x = order + (.14 if j else -.14)
            ax.scatter(np.full(db.size, x), db, color=COLORS[j], s=20, alpha=.4)
            ax.scatter(x, db.max(), color=COLORS[j], marker="D", s=46, edgecolor="white", zorder=3,
                       label=label.split()[0] if order == scores[0][0] else None)
    for label, db, color in references:
        ax.axhline(db, color=color, linestyle="--", lw=1, zorder=0)
        ax.text(12.64, db, f"{label}   {db:.1f}", color=color, va="center", fontsize=9)
    ax.set(xlim=(2.5, 12.5), xticks=range(3, 13), xlabel="Total order, including LC filter",
           ylabel="Minimum loop gain (dB)")
    ax.grid(axis="x", color="#e2eaf0")
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.legend(frameon=False, loc="lower left", ncol=2)
    fig.text(.09, .035, "20 Hz–20 kHz, 5–95% duty. 128 draws per group, not optimized limits. Ncore fit is unstable at the duty extremes.",
             color="#425b71", fontsize=9)
    with artifact(out / "by-order.png", force=True) as temp:
        fig.savefig(temp, dpi=150)
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('runs/experiments/compare'))
    args = parser.parse_args()
    out = run_directory(args.out, 'compare', {})
    populations = [population(family) for family in ("voltage", "mixed")]
    num, den = figure2(4.)
    models = [p[0] for p in populations] + [
        ("AES 1", fixture_loop(*reconstructed(AES_FIRST))),
        ("AES 2", fixture_loop(*reconstructed(AES_SECOND))),
        ("Ncore fit", fixture_loop(*reconstructed(NCORE))),
        ("Fig. 2 · 150 ns", fixture_loop(num.coef, den.coef, 150e-9)),
        ("Philips UcD · 6 Ω", fixture_loop(*philips_ucd())),
    ]
    n = sum(len(p[1]) for p in populations)
    bode, (mag, phase) = figure("Feedback transfer functions",
        f"Grey: {n} passing Sobol designs. Solid colours: best minimum loop gain in each feedback family.")
    gains, (audio, vs_duty) = figure("Loop gain at idle and under modulation",
        "Estimated return magnitude = feedback magnitude × local modulator gain. No aliasing correction.")
    for _, values, _ in populations:
        mag.semilogx(FREQ, (20*np.log10(abs(values/values[:, :1]))).T, color="#8a9fb5", alpha=.08, lw=.6)
        phase.semilogx(FREQ, np.rad2deg(np.unwrap(np.angle(values))).T, color="#8a9fb5", alpha=.08, lw=.6)
    samples = np.loadtxt(Path(__file__).with_name("data")/"loop_db.csv", delimiter=",", skiprows=1).T
    references = []
    print("Model                          Idle fs   Floor0   20kHz   Floor    max ρ")
    for j, ((label, loop), color) in enumerate(zip(models, COLORS, strict=True)):
        response, idle, duty, floor, stable = analyze(label, loop)
        if j >= 2:
            references.append((label, floor.min(), color))
        elif not stable.all():
            raise ValueError(f"screen winner failed adaptive stability: {label}")
        style = {"color": color, "lw": 2.5 if j < 2 else 1.7, "ls": "-" if j < 2 else "--", "zorder": 10-j}
        mag.semilogx(FREQ, 20*np.log10(abs(response/response[0])), label=label, **style)
        phase.semilogx(FREQ, np.rad2deg(np.unwrap(np.angle(response))), **style)
        audio.semilogx(FREQ[AUDIO], idle, label=label, **style)
        vs_duty.plot(100*duty, floor, **style)
        vs_duty.scatter(100*duty[~stable], floor[~stable], color=color, marker="x", s=24, zorder=11)
        if 2 <= j <= 4:
            keep = samples[0] <= 20
            audio.scatter(samples[0, keep]*1000, samples[j-1, keep], edgecolors=color,
                          facecolors="white", s=18, zorder=11)
    for ax in (mag, phase):
        ax.axvline(20e3, lw=1, ls=":", c="#708299")
        ax.set_xlim(20, 1e6)
        ax.set_xticks([20, 100, 1e3, 1e4, 2e4, 1e5, 1e6], ["20", "100", "1k", "10k", "20k", "100k", "1M"])
    mag.set_ylabel("Magnitude re 20 Hz (dB)")
    phase.set(xlabel="Frequency (Hz)", ylabel="Phase (degrees)")
    audio.set(xlim=(20, 20e3), xlabel="Frequency (Hz)", ylabel="Idle gain (dB)")
    audio.set_xticks([20, 100, 1e3, 5e3, 1e4, 2e4], ["20", "100", "1k", "5k", "10k", "20k"])
    vs_duty.set(xlim=(5, 95), xlabel="Duty cycle (%)", ylabel="Minimum, 20 Hz–20 kHz (dB)")
    vs_duty.set_xticks([5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95])
    by_order(out, populations, references)
    finish(out, bode, "feedback", "Bridge to comparator, including delay but excluding inversion. The dotted line marks 20 kHz. Dashed curves are reference models.")
    finish(out, gains, "loop-gain", "Circles: digitized model curves, not hardware data. Crosses: unstable Ncore-fit samples. Reference models retain their own plants and delays.")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
