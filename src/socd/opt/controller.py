"""Python definitions and the unit-cube parameter layout shared by both front ends."""
from dataclasses import dataclass, field
from numbers import Real
from typing import Literal

import numpy as np


def _finite(x):
    return isinstance(x, Real) and not isinstance(x, bool) and np.isfinite(x)


@dataclass(frozen=True)
class Range:
    low: float
    high: float
    name: str | None = None
    linear: bool = False

    def __post_init__(self):
        if not (_finite(self.low) and _finite(self.high) and self.low < self.high):
            raise ValueError("expected increasing finite bounds")
        if not isinstance(self.linear, bool):
            raise TypeError("linear must be a boolean")
        if self.name is not None and (not isinstance(self.name, str) or not self.name.isidentifier()):
            raise ValueError("use a Python identifier as the parameter name")


@dataclass(frozen=True)
class _RealRoot:
    frequency: float | Range
    right_half_plane: bool = field(default=False, kw_only=True)

    def __post_init__(self):
        f = self.frequency
        if (f.low <= 0 if isinstance(f, Range) else not _finite(f) or f < 0):
            raise ValueError("use positive frequencies in Hz, or a fixed zero for an origin root")
        if not isinstance(self.right_half_plane, bool) or (f == 0 and self.right_half_plane):
            raise ValueError("invalid right_half_plane flag")


@dataclass(frozen=True)
class _Pair(_RealRoot):
    q: float | Range

    def __post_init__(self):
        super().__post_init__()
        q = self.q.low if isinstance(self.q, Range) else self.q
        if self.frequency == 0 or not _finite(q) or q <= .5:
            raise ValueError("a complex pair needs positive frequency and Q > 0.5")


class RealPole(_RealRoot):
    pass


class RealZero(_RealRoot):
    pass


class ComplexPolePair(_Pair):
    pass


class ComplexZeroPair(_Pair):
    pass


Sensor = Literal["voltage", "current", "bridge"]
LIMITS = {"voltage": 2., "current": .1, "bridge": .01}


@dataclass(frozen=True, kw_only=True)
class Controller:
    poles: tuple[RealPole | ComplexPolePair, ...]
    zeros: tuple[RealZero | ComplexZeroPair, ...] = ()
    gain: float | Range = 1.
    sensor: Sensor = "voltage"
    taps: tuple[Sensor, ...] = ()
    reference: Literal["error", "comparator", "none"] | None = None

    def __post_init__(self):
        for key in ("poles", "zeros", "taps"):
            object.__setattr__(self, key, tuple(getattr(self, key)))
        if (not all(isinstance(p, RealPole | ComplexPolePair) for p in self.poles)
                or not all(isinstance(z, RealZero | ComplexZeroPair) for z in self.zeros)
                or degree(self.zeros) > degree(self.poles)):
            raise ValueError("use typed poles and zeros in a proper controller")
        if not isinstance(self.gain, Range) and not _finite(self.gain):
            raise ValueError("expected a finite gain or Range")
        sensors = (self.sensor, *self.taps)
        if len(set(sensors)) != len(sensors) or not set(sensors) <= LIMITS.keys():
            raise ValueError("expected distinct voltage, current or bridge sensors")
        if self.reference not in (None, "error", "comparator", "none"):
            raise ValueError("expected error, comparator or none for reference")


def degree(roots):
    return len(roots) + sum(isinstance(r, _Pair) for r in roots)


def _fields(paths, links):
    for i, path in enumerate(paths):
        for group, roots in (("pole", path.poles), ("zero", path.zeros)):
            for j, root in enumerate(roots):
                prefix = f"path{i}.{group}{j}"
                yield f"{prefix}.hz", root.frequency, "log"
                if isinstance(root, _Pair):
                    yield f"{prefix}.q", root.q, "log"
        yield f"path{i}.gain", path.gain, "gain"
        for sensor in path.taps:
            limit = LIMITS[sensor]
            for j in range(degree(path.poles) + 1):
                yield f"path{i}.{sensor}{j}", Range(-limit, limit), "gain"
    for src, dst in links:
        yield f"link.{src}.{dst}", Range(-2*np.pi*4e6, 2*np.pi*4e6), "rate"


def layout(paths, links):
    """Compile once. A repeated Range instance or explicit name denotes one coordinate."""
    slots, varying, identities = [], {}, {}
    for label, value, kind in _fields(paths, links):
        if not isinstance(value, Range):
            slots.append(float(value))
            continue
        # Keep unnamed ranges alive until the full layout is bound, including generated taps.
        key = value.name or identities.setdefault(id(value), label)
        if value.linear:
            kind = "linear"
        if varying.setdefault(key, (value, kind)) != (value, kind):
            raise ValueError(f"inconsistent bounds or mapping for {key}")
        slots.append(key)
    return tuple(slots), tuple((name, *entry) for name, entry in varying.items())


def physical(x, bounds, kind):
    lo, hi = bounds.low, bounds.high
    if kind == "log":
        return lo * (hi / lo)**x
    if lo == -hi and kind != "linear":
        k = 12 if kind == "rate" else 6
        return hi * np.sinh(k*(2*x-1))/np.sinh(float(k))
    return lo + (hi-lo)*x
