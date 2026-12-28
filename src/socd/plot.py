"""Optional Matplotlib views. Only consume existing results; never solve or show."""
from operator import index

import numpy as np

from .sim.results import (
    Characteristics,
    Distortion,
    Intermodulation,
    Solutions,
    Sweep,
    Waveform,
)


def _axis(ax):
    if ax is None:
        from matplotlib import pyplot as plt
        _, ax = plt.subplots(layout="constrained")
    return ax


def _row(values, row):
    if values.ndim == 1:
        if row is not None:
            raise ValueError("omit row for a single circuit")
        return ()
    if row is None or not 0 <= index(row) < len(values):
        raise ValueError("select one circuit with row= for a batch")
    return index(row)


def _sweep(result, field, ylabel, row, ax):
    if isinstance(result, Characteristics):
        result = result.sweep
    if isinstance(result, Solutions):
        _row(result.status, row)
        runs = [(b, ()) for b in result.branches if row is None or b.loop_index == row]
    elif isinstance(result, Sweep):
        runs = [(result, _row(result.duties, row))]
    else:
        raise TypeError("expected Solutions, Sweep or Characteristics")
    ax = _axis(ax)
    for run, key in runs:
        # Keep gaps in failed scans and never join distinct branches.
        y = np.where(run.valid[key], getattr(run, field)[key], np.nan)
        ax.plot(run.duties[key], y, marker=".", markersize=3)
    ax.set(xlabel="Duty cycle", ylabel=ylabel)
    return ax


def switching_frequency(result, *, row=None, ax=None):
    """One line per branch for Solutions, or only the selected sweep for Characteristics."""
    return _sweep(result, "frequency_hz", "Switching frequency (Hz)", row, ax)


def dc_gain(result, *, row=None, ax=None):
    """Local modulator gain versus duty."""
    return _sweep(result, "dc_gain", "DC gain", row, ax)


def stability(result, *, row=None, ax=None):
    """Magnitude of the dominant cycle multiplier; skipped or unresolved points are gaps."""
    ax = _sweep(result, "spectral_radius", "Spectral radius", row, ax)
    ax.axhline(1, color="0.4", linestyle="--", linewidth=1)
    return ax


def response(frequency_hz, values, *, row=None, axes=None):
    """Gain and unwrapped phase of an already computed complex frequency response."""
    f, values = np.asarray(frequency_hz), np.asarray(values)
    if (f.ndim != 1 or not f.size or not np.isfinite(f).all() or np.any(f <= 0) or np.any(np.diff(f) <= 0)
            or values.ndim not in (1, 2) or values.shape[-1] != len(f)):
        raise ValueError("expected increasing positive frequencies and one response per frequency")
    y = values[_row(values, row)]
    if axes is None:
        from matplotlib import pyplot as plt
        _, axes = plt.subplots(2, sharex=True, layout="constrained")
    magnitude, phase = axes
    with np.errstate(divide="ignore"):
        magnitude.semilogx(f, 20*np.log10(abs(y)))
    phase.semilogx(f, np.rad2deg(np.unwrap(np.angle(y))))
    magnitude.set_ylabel("Gain (dB)")
    phase.set(xlabel="Frequency (Hz)", ylabel="Phase (degrees)")
    return axes


def spectrum(result: Distortion | Intermodulation, *, row=None, ax=None):
    """Discrete THD/IMD lines relative to the root-sum-square carrier amplitude."""
    a = result.amplitudes[_row(result.amplitudes, row)]
    carriers = 2 if isinstance(result, Intermodulation) else 1
    reference = np.linalg.norm(a[:carriers])
    if not np.isfinite(reference) or reference <= 0:
        raise ValueError("no usable carrier amplitude")
    with np.errstate(divide="ignore"):
        db = 20*np.log10(a/reference)
    ax = _axis(ax)
    for part, marker, name in ((slice(carriers), "o", "Carrier"), (slice(carriers, None), "x", "Distortion")):
        ax.plot(result.frequency_hz[part], db[part], marker, label=name)
    ax.set(xlabel="Frequency (Hz)", ylabel="Level relative to carriers (dB)")
    ax.legend()
    return ax


def waveform(wave: Waveform, *, ax=None):
    """Sampled signals, with the bridge held between samples."""
    ax = _axis(ax)
    ax.step(wave.time_s, wave.bridge, where="post", label="Bridge")
    if wave.output is None:
        ax.plot(wave.time_s, wave.feedback, label="Feedback")
        ax.step(wave.time_s, wave.threshold, where="post", label="Threshold")
    else:
        ax.plot(wave.time_s, wave.output, label="Output")
        ax.step(wave.time_s, wave.input_voltage, where="post", label="Input")
    ax.set(xlabel="Time (s)", ylabel="Signal level")
    ax.legend()
    return ax


def characteristics(result, *, row=None):
    """Six synchronized panels for existing solutions or a characterization."""
    from matplotlib import pyplot as plt

    _row(result.sweep.status if isinstance(result, Characteristics) else result.status, row)
    _, axes = plt.subplots(3, 2, sharex=True, figsize=(10, 8), layout="constrained")
    for ax, (field, label) in zip(axes.flat, (
        ("frequency_hz", "Switching frequency (Hz)"), ("dc_gain", "DC gain"),
        ("spectral_radius", "Spectral radius"), ("dc_input", "Comparator DC input"),
        ("threshold_clearance", "Threshold clearance"), ("edge_slope_per_period", "Slope per period"),
    ), strict=True):
        _sweep(result, field, label, row, ax)
        if field == "spectral_radius":
            ax.axhline(1, color="0.4", linestyle="--", linewidth=1)
    if isinstance(result, Characteristics):
        key = _row(result.sweep.duties, row)
        missing = result.sweep.duties[key][~result.sweep.valid[key]]
        uncertain = result.sweep.duties[key][result.sweep.valid[key] & ~result.diagnostics.converged[key]]
        for duties, color, label in ((missing, "red", "Invalid"), (uncertain, "orange", "Unconverged")):
            if duties.size:
                ax = axes[0, 0]
                ax.plot(duties, np.zeros_like(duties), "|", color=color, transform=ax.get_xaxis_transform(),
                        label=label, clip_on=False)
                ax.legend()
    return axes


def compare(results):
    """Overlay named, single-circuit characterizations with consistent colors."""
    from matplotlib import pyplot as plt

    _, axes = plt.subplots(3, sharex=True, figsize=(8, 7), layout="constrained")
    for name, result in results.items():
        for ax, field, label in zip(axes, ("frequency_hz", "dc_gain", "spectral_radius"),
                                   ("Switching frequency (Hz)", "DC gain", "Spectral radius"), strict=True):
            _sweep(result.sweep, field, label, None, ax)
            ax.lines[-1].set_label(name)
    axes[-1].axhline(1, color="0.4", linestyle="--", linewidth=1)
    axes[0].legend()
    return axes
