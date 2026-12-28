"""Resolution checks and interval-wide characteristics of a selected mode."""
from operator import index

import numpy as np

from ._branches import selected_sweep, selected_timing
from ._symmetry import expand_branches, expand_grid, fold
from .results import Characteristics, Diagnostics, SolveStatus
from .settings import _band, _duties


def characterize(loop, settings, bounds, audio, target, mode, budget,
                 duty_points, min_duty_step, refinement_scale, audio_points, include_duties, include_branches):
    bounds = _band(bounds, "duty_range")
    audio = _band(audio, "audio_band_hz")
    low, high = bounds
    if high >= 1 or mode not in ("adaptive", "screen") or index(budget) < 1:
        raise ValueError("use 0 < low < high < 1, positive max_evaluations and mode='adaptive' or 'screen'")
    if target is not None and (np.ndim(target) or not np.isfinite(target) or target <= 0):
        raise ValueError("target_frequency_hz must be a positive finite scalar")
    target = np.nan if target is None else float(target)
    circuits, single = loop._circuits, loop._single
    if index(duty_points) < 2 or index(audio_points) < 2:
        raise ValueError("duty_points and audio_points must be at least two")
    if not 0 < min_duty_step < 1 or not np.isfinite(refinement_scale) or refinement_scale <= 0:
        raise ValueError("need 0 < min_duty_step < 1 and a positive finite refinement_scale")
    seed = np.linspace(low, high, duty_points)
    # Avoid a second, nearly identical idle point from linspace rounding.
    if low < .5 < high:
        middle = seed[1:-1]
        middle[abs(middle - .5) < 1e-15] = .5
    seed = np.unique(seed)
    if include_duties is not None:
        extra = _duties(include_duties)
        if extra[0] < low or extra[-1] > high:
            raise ValueError("include_duties must lie within duty_range")
        # Prefer an explicit limit to its rounded linspace neighbour.
        for duty in extra:
            middle = seed[1:-1]
            middle[abs(middle - duty) < 1e-15] = duty
        seed = np.union1d(seed, extra)
    backend = settings._backend
    axis, folded = fold(seed)
    scan = loop._scan(axis, settings, target=target, mode=mode, budget=budget,
                      min_duty_step=min_duty_step, refinement_scale=refinement_scale)
    h, data, codes, count, complete = scan[:5]
    idle = np.argmax(h == .5, axis=1)
    rows = np.arange(h.shape[0])
    idle_frequency = data[1, 0, rows, idle]
    required = codes[1, rows, idle] == SolveStatus.AMBIGUOUS
    # Canonical duties are sorted from the outer limit toward idle. Exclude
    # continuation beyond the requested interval before mirroring any results.
    lengths = (h <= axis[-1]).sum(axis=1)
    grid = np.where(h <= axis[-1], h, np.nan)
    runs, timing, competitors, stable = selected_timing(circuits, scan, settings, grid, include_branches)
    coverage = complete & ((codes[-1] == SolveStatus.OK) | np.isnan(grid)).all(axis=1)
    audio_gain, audio_frequency, crossover, margin = backend.frequency_metrics(
        circuits, data[-1, 0], data[-1, 2], np.where(coverage, lengths, 0), audio, audio_points,
    )
    h, indices = expand_grid(grid, seed, folded)
    padding = np.isnan(h)
    data = np.take_along_axis(data, indices[None, None], axis=-1)
    data[:, 1, h > .5] *= -1
    codes = np.take_along_axis(codes, indices[None], axis=-1)
    data[:, :, padding] = np.nan
    codes[:, padding] = SolveStatus.BRANCH_LOST
    crossover = np.where(padding, np.nan, np.take_along_axis(crossover, indices, axis=1))
    margin = np.where(padding, np.nan, np.take_along_axis(margin, indices, axis=1))
    base, fine = data
    df, dv, dg = abs(fine[:3] - base[:3])
    agreement = ((codes == SolveStatus.OK).all(axis=0)
                 & (df <= 1e-4 * fine[0]) & (dv <= 1e-3 * fine[4]) & np.isfinite(dg)
                 & (dg <= 1e-3 * abs(fine[2]))
                 & np.isclose(base[3:5], fine[3:5], rtol=5e-3, atol=0).all(axis=0))
    converged = complete & (agreement | padding).all(axis=1)
    sweep = selected_sweep(timing, indices, h, fine, codes[1], single)
    if high > .5 and include_branches:
        sources = np.take_along_axis(grid, indices, axis=1)
        sources[padding] = np.nan
        runs = expand_branches(runs, h, sources)

    def shape(values):
        if not single:
            return values
        return values[0].item() if values.ndim == 1 else values[0]

    locations = {}

    def extremum(name, values, maximum=False):
        valid = (np.isfinite(values) | padding).all(axis=1) & coverage
        compare = np.where(np.isfinite(values), values, -np.inf if maximum else np.inf)
        j = compare.argmax(axis=1) if maximum else compare.argmin(axis=1)
        value = values[rows, j]
        # Opposite duties often tie to solver precision. Keep the actual extremum,
        # but report the first equivalent sample regardless of reduction order.
        tied = np.isclose(values, value[:, None], rtol=1e-8, atol=1e-12 if name == "peak_dc_nonlinearity" else 0)
        locations[name] = shape(np.where(valid, h[rows, tied.argmax(axis=1)], np.nan))
        return shape(np.where(valid, value, np.nan))

    # Normalized endpoints are ±1/2, so trapezoidal weights sum to one and
    # the weighted mean of x is zero. Repeated right endpoints add no area.
    x = np.where(padding, .5, (h - low) / (high - low) - .5)
    dc = np.where(padding, 0., fine[1])
    intercept = np.trapezoid(dc, x, axis=1)
    slope = np.trapezoid(x*dc, x, axis=1) / np.trapezoid(x*x, x, axis=1)
    residual = abs(fine[1] - intercept[:, None] - slope[:, None]*x)

    minimum = np.atleast_1d(extremum("min_dc_gain", fine[2]))
    maximum = np.atleast_1d(extremum("max_dc_gain", fine[2], True))
    ripple = np.full(len(rows), np.nan)
    positive = minimum > 0
    ripple[positive] = 20*np.log10(maximum[positive] / minimum[positive])
    locations["min_audio_loop_gain_db"] = shape(np.where(
        np.isfinite(audio_gain), locations["min_dc_gain"], np.nan
    ))
    diagnostics = Diagnostics(*(shape(x) for x in (df, dv, dg, agreement, count, complete, crossover, margin)))

    return Characteristics(
        _feedback=circuits[:3], duty_range=bounds, sweep=sweep, diagnostics=diagnostics,
        full_duty_coverage=shape(coverage), converged=shape(converged), idle_frequency_hz=shape(idle_frequency),
        min_frequency_hz=extremum("min_frequency_hz", fine[0]),
        max_frequency_hz=extremum("max_frequency_hz", fine[0], True),
        min_edge_slope=extremum("min_edge_slope", fine[3]),
        min_threshold_clearance=extremum("min_threshold_clearance", fine[4]),
        peak_dc_nonlinearity=extremum("peak_dc_nonlinearity", residual, True),
        dc_gain_ripple_db=shape(ripple), min_audio_loop_gain_db=shape(audio_gain),
        min_audio_loop_gain_frequency_hz=shape(audio_frequency),
        max_spectral_radius=extremum("max_spectral_radius", np.atleast_2d(sweep.spectral_radius), True),
        max_decay_time_s=extremum("max_decay_time_s", np.atleast_2d(sweep.decay_time_s), True),
        worst_duty=locations, branches=runs, selection_required=shape(required),
        has_competitor=shape(competitors), has_stable_competitor=shape(stable),
    )
