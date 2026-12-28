"""Batched nominal feedback objectives, independent of the search algorithm."""
from dataclasses import dataclass

import numpy as np

from socd import SolverOptions, StabilityStatus

from .architecture import Architecture
from .space import NOMINAL, Space

# Cover low-frequency competing modes without scanning every subharmonic down to DC.
DEFAULT_OPTIONS = SolverOptions(frequency_range_hz=(1e4, 1e6), cuda_workspace_mib=512)


@dataclass(frozen=True, kw_only=True)
class Requirements:
    """Design limits, independent of the physical corners and numerical solver."""
    stability_duty_range: tuple[float, float] = (.10, .90)
    characterization_duty_range: tuple[float, float] = (.05, .95)
    max_spectral_radius: float = 1.
    idle_frequency_range_hz: tuple[float, float] = (400e3, 600e3)
    target_frequency_hz: float | None = None
    switching_frequency_range_hz: tuple[float, float] | None = None
    min_edge_slope: float = 0.
    min_threshold_clearance: float = 0.
    audio_band_hz: tuple[float, float] = (20., 20e3)

    def __post_init__(self):
        for name in ("stability_duty_range", "characterization_duty_range", "idle_frequency_range_hz",
                     "switching_frequency_range_hz", "audio_band_hz"):
            pair = getattr(self, name)
            if name == "switching_frequency_range_hz" and pair is None:
                continue
            values = np.asarray(pair)
            if (values.shape != (2,) or values.dtype.kind not in "fiu" or not np.isfinite(values).all()
                    or not 0 < values[0] < values[1]):
                raise ValueError(f"{name} must be a positive increasing pair")
            object.__setattr__(self, name, tuple(map(float, values)))
        low, high = self.characterization_duty_range
        left, right = self.stability_duty_range
        if not low <= left < .5 < right <= high < 1:
            raise ValueError("stability_duty_range must span idle inside characterization_duty_range within (0, 1)")
        if low > .25 or high < .75:
            raise ValueError("characterization_duty_range must cover the 0.5 peak THD test")
        for name in ("max_spectral_radius", "min_edge_slope", "min_threshold_clearance", "target_frequency_hz"):
            value = getattr(self, name)
            if name == "target_frequency_hz" and value is None:
                continue
            if not np.isscalar(value) or np.asarray(value).dtype.kind not in "fiu" or not np.isfinite(value):
                raise ValueError(f"{name} must be a finite real number")
        if not 0 < self.max_spectral_radius <= 1:
            raise ValueError("max_spectral_radius must be in (0, 1]")
        if not all(0 <= v < np.inf for v in (self.min_edge_slope, self.min_threshold_clearance)):
            raise ValueError("crossing margins must be finite and nonnegative")
        lo, hi = self.idle_frequency_range_hz
        if self.target_frequency_hz is not None and not lo <= self.target_frequency_hz <= hi:
            raise ValueError("target_frequency_hz must lie inside idle_frequency_range_hz")
        if self.switching_frequency_range_hz is not None:
            a, b = self.switching_frequency_range_hz
            if a > hi or b < lo:
                raise ValueError("switching and idle frequency ranges must overlap")


_DEFAULT_REQUIREMENTS = Requirements()


@dataclass(frozen=True)
class Evaluation:
    objectives: dict[str, np.ndarray]  # minimize each column
    constraints: dict[str, np.ndarray]  # finite and <= 0
    diagnostics: dict[str, np.ndarray]

    @property
    def stable(self):
        c = self.constraints
        return ~(c["missing_mode"] | c["unstable"] | c["unverified_stability"]
                 | c.get("unresolved_realization", False))

    @property
    def retry(self):
        """Complete, stable, in-band rows that failed the two-resolution check."""
        c = self.constraints
        return c["unconverged"] & np.logical_and.reduce([
            np.isfinite(v) & (v <= 0) for k, v in c.items() if k != "unconverged"
        ])

    @property
    def feasible(self):
        return (np.logical_and.reduce([np.isfinite(v) & (v <= 0) for v in self.constraints.values()])
                & np.logical_and.reduce([np.isfinite(v) for v in self.objectives.values()]))


def _nearest_idle(duties):
    distance = np.abs(duties - .5)
    nearest = np.isclose(distance, np.fmin.reduce(distance, axis=1, keepdims=True), rtol=0, atol=1e-15)
    return np.fmin.reduce(np.where(nearest, duties, np.nan), axis=1)


def _stable_depth(sw):
    # Stop at the first gap in each direction; a second stable island doesn't count.
    h = sw.duties
    bad = ~sw.stable | ~sw.valid
    left = np.max(np.where(bad & (h <= .5), h, -np.inf), axis=1)
    right = np.min(np.where(bad & (h >= .5), h, np.inf), axis=1)
    inside = (h > left[:, None]) & (h < right[:, None])
    low = np.min(np.where(inside, h, .5), axis=1)
    high = np.max(np.where(inside, h, .5), axis=1)
    return 2*np.minimum(.5-low, high-.5)


THD_TESTS = tuple((f, a) for f in (1e3, 6e3) for a in (.25, .5))
IMD_TONES = (19e3, 20e3)
IMD_LEVELS = (.15, .2)
BANDWIDTH_HZ = 22e3


def _evaluate(loop, mode, options, req):
    lo, hi = req.idle_frequency_range_hz
    result = loop.characterize(
        req.characterization_duty_range, include_duties=req.stability_duty_range,
        audio_band_hz=req.audio_band_hz, target_frequency_hz=req.target_frequency_hz or (lo+hi)/2,
        mode=mode, options=options,
    )
    sw = result.sweep
    idle = result.idle_frequency_hz
    thd = [result.estimate_distortion(f, m, bandwidth_hz=BANDWIDTH_HZ).thd_db for f, m in THD_TESTS]
    imd = [result.estimate_imd(IMD_TONES, (a, a), bandwidth_hz=BANDWIDTH_HZ).imd_db for a in IMD_LEVELS]
    left, right = req.stability_duty_range
    normal = (sw.duties >= left) & (sw.duties <= right)
    # The frequency factor min |G| is duty-independent. Reuse the wide scan's audio grid.
    minimum = np.where(normal, sw.dc_gain, np.inf).min(axis=1)
    maximum = np.where(normal, sw.dc_gain, -np.inf).max(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        full_minimum = np.where(np.isnan(sw.duties), np.inf, sw.dc_gain).min(axis=1)
        gain = result.min_audio_loop_gain_db + 20*np.log10(minimum / full_minimum)
        ripple = 20*np.log10(maximum / minimum)
    objectives = {
        "thd_db": np.maximum.reduce(thd),
        "imd_db": np.maximum.reduce(imd),
        "negative_audio_gain_db": -gain,
        "gain_ripple_db": ripple,
    }
    unstable = np.isin(sw.stability_status, (StabilityStatus.UNSTABLE, StabilityStatus.MARGINAL))
    radius = np.max(np.where(normal, sw.spectral_radius, -np.inf), axis=1)
    depth = _stable_depth(sw)
    objectives["negative_stable_modulation"] = -depth
    constraints = {
        "missing_mode": ~result.full_duty_coverage | result.selection_required,
        "unconverged": ~result.converged,
        "unstable": (normal & unstable).any(axis=1),
        "unverified_stability": (normal & ~sw.stable & sw.valid & ~unstable).any(axis=1),
        "radius_excess": radius - req.max_spectral_radius,
        "idle_low": 1 - idle/lo,
        "idle_high": idle/hi - 1,
        "bad_crossing": ~((result.min_edge_slope > req.min_edge_slope)
                          & (result.min_threshold_clearance > req.min_threshold_clearance)),
    }
    if req.switching_frequency_range_hz is not None:
        lower, upper = req.switching_frequency_range_hz
        constraints["switching_low"] = 1 - result.min_frequency_hz/lower
        constraints["switching_high"] = result.max_frequency_hz/upper - 1
    diagnostics = {
        "min_full_audio_gain_db": result.min_audio_loop_gain_db,
        "full_gain_ripple_db": result.dc_gain_ripple_db,
        "normal_max_radius": radius,
        "stable_modulation": depth,
        "stable_power_fraction": depth**2,
        "first_instability_duty": _nearest_idle(np.where(unstable, sw.duties, np.nan)),
        "idle_hz": idle,
        "min_hz": result.min_frequency_hz,
        "max_hz": result.max_frequency_hz,
        "max_radius": result.max_spectral_radius,
        "min_slope": result.min_edge_slope,
        "min_clearance": result.min_threshold_clearance,
        "competitor": result.has_competitor,
        "stable_competitor": result.has_stable_competitor,
    }
    return Evaluation(objectives, constraints, diagnostics)


def evaluate(space: Space | Architecture, points, *, plants=(NOMINAL,), requirements: Requirements = _DEFAULT_REQUIREMENTS,
             mode="screen", options=DEFAULT_OPTIONS):
    """One batched scan per plant. Never average away a failed corner or a NaN."""
    if not options.stability or not plants:
        raise ValueError("screening requires stability and at least one plant")
    rows = []
    for plant in plants:
        if isinstance(space, Architecture):
            loop, failed = space.screen_batch(points, plant)
            result = _evaluate(loop, mode, options, requirements)
            result.constraints["unresolved_realization"] = failed
        else:
            result = _evaluate(space.decode(points, plant), mode, options, requirements)
        rows.append(result)
    if len(rows) == 1:
        return rows[0]
    nominal = rows[0]
    objectives = {k: np.maximum.reduce([r.objectives[k] for r in rows]) for k in nominal.objectives}
    objectives["idle_spread_hz"] = np.ptp([r.diagnostics["idle_hz"] for r in rows], axis=0)
    constraints = {k: np.maximum.reduce([r.constraints[k] for r in rows]) for k in nominal.constraints}
    diagnostics = {}
    for key in nominal.diagnostics:
        values = [r.diagnostics[key] for r in rows]
        if key == "idle_hz":
            diagnostics[key] = values[0]
        elif key == "first_instability_duty":
            diagnostics[key] = _nearest_idle(np.column_stack(values))
        else:
            lower_is_worse = key.startswith("min_") or key in ("stable_modulation", "stable_power_fraction")
            operation = np.minimum if lower_is_worse else np.maximum
            diagnostics[key] = operation.reduce(values)
    return Evaluation(objectives, constraints, diagnostics)
