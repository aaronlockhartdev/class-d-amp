"""Batched nominal feedback objectives, independent of the search algorithm."""
from dataclasses import dataclass, replace

import numpy as np
from scipy.stats import qmc

from socd.sim import SolverOptions, StabilityStatus

from .architecture import Architecture
from .loads import NOMINAL, Plant, _PlantBatch
from .space import Space, _coordinates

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

    def with_modulation(self, depth: float):
        """Require symmetric steady stability; widen the characterization sweep if needed."""
        if not np.isscalar(depth) or np.asarray(depth).dtype.kind not in "fiu" or not 0 < depth < 1:
            raise ValueError("modulation depth must be a fraction between 0 and 1, e.g. 0.84")
        percent = 100 * float(depth)
        left, right = (100-percent)/200, (100+percent)/200
        low, high = self.characterization_duty_range
        return replace(self, stability_duty_range=(left, right),
                       characterization_duty_range=(min(low, left), max(high, right)))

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
    objectives: dict[str, np.ndarray]  # direction set by objective scale
    constraints: dict[str, np.ndarray]  # finite and <= 0
    diagnostics: dict[str, np.ndarray]

    def take(self, indices):
        return Evaluation(*({k: v[indices] for k, v in group.items()}
                            for group in (self.objectives, self.constraints, self.diagnostics)))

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


@dataclass(frozen=True, kw_only=True)
class Measurements:
    """Bridge peak levels. Both fidelity levels use the same test conditions."""
    thd: tuple[tuple[float, float], ...] = tuple((f, a) for f in (1e3, 6e3) for a in (.25, .5))
    imd_tones: tuple[float, float] = (19e3, 20e3)
    imd_levels: tuple[float, ...] = (.15, .2)
    bandwidth_hz: float = 22e3
    thd_target_db: float = -110.
    imd_target_db: float = -115.

    def __post_init__(self):
        for name, ndim in (("thd", 2), ("imd_tones", 1), ("imd_levels", 1)):
            a = np.asarray(getattr(self, name))
            if (a.ndim != ndim or not a.size or a.dtype.kind not in "fiu"
                    or (ndim == 2 and a.shape[1] != 2) or not np.all(np.isfinite(a) & (a > 0))):
                raise ValueError(f"invalid {name} test conditions")
            object.__setattr__(self, name, tuple(map(tuple, a.tolist())) if ndim == 2 else tuple(a.tolist()))
        if len(self.imd_tones) != 2 or self.imd_tones[0] >= self.imd_tones[1]:
            raise ValueError("expected two increasing IMD tones")
        if not np.isfinite([self.bandwidth_hz, self.thd_target_db, self.imd_target_db]).all() or (
                self.bandwidth_hz < max(self.imd_tones[1], 2 * max(f for f, _ in self.thd))):
            raise ValueError("expected finite targets and bandwidth covering the tones and second harmonics")

    def distortion(self, thd, imd):
        return np.maximum(thd - self.thd_target_db, imd - self.imd_target_db)


DEFAULT_TESTS = Measurements()


@dataclass(frozen=True)
class Objective:
    """A metric in physical units. A higher best than reference means maximize."""
    metric: str
    best: float
    reference: float

    def __post_init__(self):
        if not isinstance(self.metric, str):
            raise TypeError("metric must be a name")
        if not self.metric or self.best == self.reference or not np.isfinite([self.best, self.reference]).all():
            raise ValueError("an objective needs a metric and two distinct finite scale endpoints")


DEFAULT_OBJECTIVES = (
    Objective("thd_db", -130., -60.), Objective("imd_db", -135., -60.),
    Objective("audio_gain_db", 60., 15.), Objective("gain_ripple_db", 0., 20.),
    Objective("stable_modulation", 1., .7),
)
IDLE_SPREAD = Objective("idle_spread_hz", 0., 200e3)
_METRICS = {o.metric for o in DEFAULT_OBJECTIVES} | {
    "distortion_db", "stable_power_fraction", "peak_dc_nonlinearity", "min_full_audio_gain_db",
    "full_gain_ripple_db", "normal_max_radius", "first_instability_duty", "idle_hz", "min_hz",
    "max_hz", "max_radius", "min_slope", "min_clearance", "competitor", "stable_competitor",
}


@dataclass(frozen=True)
class _DelaySpace:
    """Append a nominal delay coordinate without changing the controller's slots."""
    controller: Architecture | Space
    minimum_s: float
    maximum_s: float
    reference_s: float

    def __post_init__(self):
        if (not isinstance(self.controller, (Space, Architecture))
                or not 0 < self.minimum_s < self.maximum_s < np.inf or not 0 < self.reference_s < np.inf):
            raise ValueError('need a positive nominal delay and a minimum below the idle half-period limit')
        if 'delay_s' in self.controller.values(np.zeros((1, self.controller.dimension))):
            raise ValueError('delay_s is reserved for the propagation delay')

    @property
    def order(self):
        return self.controller.order

    @property
    def feedback(self):
        return self.controller.feedback

    @property
    def dimension(self):
        return self.controller.dimension + 1

    def describe(self):
        c = self.controller
        base = c.describe() if isinstance(c, Architecture) else str(c)
        return (f'{base}\nx{c.dimension}: nominal delay {self.minimum_s*1e9:g}–{self.maximum_s*1e9:g} ns (log); '
                f'plant delays relative to {self.reference_s*1e9:g} ns')

    def sobol(self, power, seed):
        return qmc.Sobol(self.dimension, rng=np.random.default_rng(seed)).random_base2(power)

    def _split(self, points):
        x = _coordinates(points, self.dimension)
        return x[:, :-1], self.minimum_s*(self.maximum_s/self.minimum_s)**x[:, -1]

    def values(self, points):
        x, delays = self._split(points)
        return dict(self.controller.values(x), delay_s=delays)

    def _batch(self, points, plant):
        x, delays = self._split(points)
        return x, _PlantBatch((plant,), delays*(plant.delay_s/self.reference_s))

    def screen_batch(self, points, plant):
        return self.controller.screen_batch(*self._batch(points, plant))

    def decode(self, points, plant=None):
        if plant is None:
            plant = replace(NOMINAL, delay_s=self.reference_s)
        return self.controller.decode(*self._batch(points, plant))

    def amplifier(self, point, plant=None):
        x, delays = self._split([point])
        ratio = 1. if plant is None else plant.delay_s/self.reference_s
        return self.controller.amplifier(x[0], replace(plant or NOMINAL, delay_s=delays[0]*ratio))


@dataclass(frozen=True)
class Problem:
    space: Architecture | Space | _DelaySpace
    objectives: tuple[Objective, ...] | None = None
    requirements: Requirements = _DEFAULT_REQUIREMENTS
    measurements: Measurements = DEFAULT_TESTS
    plants: tuple = (NOMINAL,)

    def __post_init__(self):
        if not isinstance(self.space, (Architecture, Space, _DelaySpace)):
            raise TypeError("supply an Architecture or Space")
        if not isinstance(self.requirements, Requirements) or not isinstance(self.measurements, Measurements):
            raise TypeError("supply Requirements and Measurements")
        object.__setattr__(self, "plants", tuple(self.plants))
        if not self.plants or not all(isinstance(p, Plant) for p in self.plants):
            raise ValueError("supply at least one Plant")
        if self.plants[0].load_ohm is None:
            raise ValueError("the nominal plant must be loaded")
        if self.objectives is not None:
            object.__setattr__(self, "objectives", tuple(self.objectives))
        if not all(isinstance(o, Objective) for o in self.resolved_objectives):
            raise TypeError("supply Objective instances")
        if not self.resolved_objectives or len(self.scales) != len(self.resolved_objectives):
            raise ValueError("need distinct objectives")
        available = _METRICS | ({IDLE_SPREAD.metric} if len(self.plants) > 1 else set())
        if unknown := self.scales.keys() - available:
            raise ValueError(f"unknown or unavailable objective: {sorted(unknown)}; choose from {sorted(available)}")
        low, high = self.requirements.characterization_duty_range
        tests = self.measurements
        peak = max(max(a for _, a in tests.thd), 2 * max(tests.imd_levels))
        if peak > min(1 - 2*low, 2*high - 1) + 1e-15:
            raise ValueError("characterization_duty_range must cover the measurement amplitudes")

    def with_delay(self, minimum_s=50e-9):
        """Optimize nominal propagation delay, keeping the relative delay of each corner."""
        if isinstance(self.space, _DelaySpace):
            raise TypeError("delay is already a search coordinate")
        nominal = self.plants[0]
        if (not np.isscalar(minimum_s) or np.asarray(minimum_s).dtype.kind not in "fiu"
                or nominal.delay_s <= 0):
            raise ValueError("expected positive minimum and nominal propagation delays")
        slow = replace(nominal, delay_s=nominal.delay_s*1.05)
        corners = [replace(nominal, delay_s=nominal.delay_s*.95), slow]
        if not getattr(self.space, "bare", False):
            corners.extend(replace(p, load_ohm=None, speaker=None, parallel_rc=None) for p in (nominal, slow))
        plants = tuple(dict.fromkeys((*self.plants, *corners)))
        factor = max(p.delay_s for p in plants)/nominal.delay_s
        ceiling = 1/(2*self.requirements.idle_frequency_range_hz[0]*factor)
        space = _DelaySpace(self.space, float(minimum_s), ceiling, nominal.delay_s)
        return replace(self, space=space, plants=plants)

    @property
    def resolved_objectives(self):
        if self.objectives is None:
            return DEFAULT_OBJECTIVES + ((IDLE_SPREAD,) if len(self.plants) > 1 else ())
        return self.objectives

    @property
    def scales(self):
        return {o.metric: (o.best, o.reference) for o in self.resolved_objectives}

    def evaluate(self, points, *, mode="screen", options=DEFAULT_OPTIONS):
        points = _coordinates(points, self.space.dimension)
        _, first, inverse = np.unique(points, axis=0, return_index=True, return_inverse=True)
        if len(first) == len(points):
            return self._evaluate(points, mode, options)
        return self._evaluate(points[first], mode, options).take(inverse)

    def _evaluate(self, points, mode, options, batches=None):
        metrics, constraints = _corners(self, points, mode, options, batches)
        metrics["stable_power_fraction"] = metrics["stable_modulation"]**2
        metrics["distortion_db"] = self.measurements.distortion(metrics["thd_db"], metrics["imd_db"])
        return Evaluation({key: metrics[key] for key in self.scales}, constraints, metrics)


def _performance(result, normal, tests):
    sw = result.sweep
    kwargs = {"bandwidth_hz": tests.bandwidth_hz}
    thd = [result.estimate_distortion(f, m, **kwargs).thd_db for f, m in dict.fromkeys(tests.thd)]
    imd = [result.estimate_imd(tests.imd_tones, (a, a), **kwargs).imd_db
           for a in dict.fromkeys(tests.imd_levels)]
    # The frequency factor min |G| is duty-independent. Reuse the wide scan's audio grid.
    minimum = np.where(normal, sw.dc_gain, np.inf).min(axis=1)
    maximum = np.where(normal, sw.dc_gain, -np.inf).max(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        full_minimum = np.where(np.isnan(sw.duties), np.inf, sw.dc_gain).min(axis=1)
        gain = result.min_audio_loop_gain_db + 20*np.log10(minimum / full_minimum)
        ripple = 20*np.log10(maximum / minimum)
    return {
        "thd_db": np.maximum.reduce(thd),
        "imd_db": np.maximum.reduce(imd),
        "audio_gain_db": gain,
        "gain_ripple_db": ripple,
        "min_full_audio_gain_db": result.min_audio_loop_gain_db,
        "full_gain_ripple_db": result.dc_gain_ripple_db,
        "peak_dc_nonlinearity": result.peak_dc_nonlinearity,
        "stable_modulation": _stable_depth(sw),
    }


def _constraints(result, req, normal, unstable, radius):
    sw = result.sweep
    idle = result.idle_frequency_hz
    lo, hi = req.idle_frequency_range_hz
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
    return constraints


def _evaluate(loop, mode, options, req, tests, *, speaker=False):
    lo, hi = req.idle_frequency_range_hz
    result = loop.characterize(
        req.characterization_duty_range, include_duties=req.stability_duty_range,
        audio_band_hz=req.audio_band_hz, target_frequency_hz=req.target_frequency_hz or (lo+hi)/2,
        mode=mode, options=options, include_branches=mode != "screen",
        # Slow mechanical modes trigger dense subdivision near the unit circle.
        max_evaluations=2048 if speaker else 500,
    )
    sw = result.sweep
    left, right = req.stability_duty_range
    normal = (sw.duties >= left) & (sw.duties <= right)
    unstable = np.isin(sw.stability_status, (StabilityStatus.UNSTABLE, StabilityStatus.MARGINAL))
    radius = np.max(np.where(normal, sw.spectral_radius, -np.inf), axis=1)
    constraints = _constraints(result, req, normal, unstable, radius)
    diagnostics = {
        "normal_max_radius": radius,
        "first_instability_duty": _nearest_idle(np.where(unstable, sw.duties, np.nan)),
        "idle_hz": result.idle_frequency_hz,
        "min_hz": result.min_frequency_hz,
        "max_hz": result.max_frequency_hz,
        "max_radius": result.max_spectral_radius,
        "min_slope": result.min_edge_slope,
        "min_clearance": result.min_threshold_clearance,
        "competitor": result.has_competitor,
        "stable_competitor": result.has_stable_competitor,
    }
    if tests is not None:
        diagnostics.update(_performance(result, normal, tests))
    return diagnostics, constraints


def _corners(problem, points, mode, options, batches=None):
    """One batched scan per plant. Never average away a failed corner or a NaN."""
    plants, space = problem.plants, problem.space
    if not options.stability:
        raise ValueError("screening requires stability and at least one plant")
    rows, limits = [], []
    loaded = []
    if batches is None:
        batches = plants = tuple(dict.fromkeys(plants))
    for plant, batch in zip(plants, batches, strict=True):
        # Open circuit is a stability/operating-limit check, never an audio objective.
        measurements = problem.measurements if plant.load_ohm is not None else None
        opts = options
        if measurements is None:
            # The lossless LC pole is singular. Track only the branch above resonance.
            low, high = options.frequency_range_hz
            filters = getattr(batch, "plants", (plant,))
            resonances = [1/(2*np.pi*np.sqrt(p.inductance_h*p.capacitance_f)) for p in filters]
            start = max(low, resonances[0]*(1+1e-8))
            if any(max(low, f*(1+1e-8)) != start for f in resonances):
                raise ValueError("open-circuit population needs a common scan above all LC resonances")
            if start != low:
                opts = replace(options, frequency_range_hz=(start, high))
        loop, failed = space.screen_batch(points, batch)
        metrics, constraints = _evaluate(loop, mode, opts, problem.requirements, measurements,
                                         speaker=plant.speaker is not None)
        if failed is not None:
            constraints["unresolved_realization"] = failed
        limits.append(constraints)
        rows.append(metrics)
        if measurements is not None:
            loaded.append(metrics)
    if len(problem.plants) == 1:
        return rows[0], limits[0]
    constraints = {k: np.maximum.reduce([r[k] for r in limits]) for k in limits[0]}
    metrics = {"idle_spread_hz": np.ptp([r["idle_hz"] for r in loaded], axis=0)}
    for key in rows[0]:
        # Open circuits omit the loaded performance metrics, never a failing value.
        values = [r[key] for r in rows if key in r]
        if key == "idle_hz":
            metrics[key] = values[0]
        elif key == "first_instability_duty":
            metrics[key] = _nearest_idle(np.column_stack(values))
        else:
            lower_is_worse = key.startswith("min_") or key in ("audio_gain_db", "stable_modulation")
            metrics[key] = (np.minimum if lower_is_worse else np.maximum).reduce(values)
    return metrics, constraints
