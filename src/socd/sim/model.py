"""One circuit, shared by the periodic and free-running solvers."""

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
from numpy.polynomial import Polynomial
from numpy.typing import ArrayLike
from scipy.linalg import matrix_balance


def real(value, name):
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real")
    x = np.asarray(value, float)
    if not x.size or not np.isfinite(x).all():
        raise ValueError(f"{name} must be finite and nonempty")
    return x


def scalar(value, name):
    x = real(value, name)
    if x.ndim:
        raise ValueError(f"{name} must be scalar")
    return x.item()


def positive(value, name):
    x = scalar(value, name)
    if x <= 0:
        raise ValueError(f"{name} must be positive")
    return x


def _roots(values):
    roots = np.array(values, complex)
    if roots.ndim != 1 or not np.isfinite(roots).all():
        raise ValueError("expected a vector of finite roots")
    if not np.array_equal(np.sort(roots), np.sort(roots.conj())):
        raise ValueError("complex roots must occur in conjugate pairs")
    roots.flags.writeable = False
    return roots


class Matrix(NamedTuple):
    a: np.ndarray
    b: np.ndarray
    c: np.ndarray
    d: float
    scale: np.ndarray
    input_b: np.ndarray
    input_d: float
    measurement: np.ndarray | None

    @classmethod
    def balanced(cls, a, b, c, d, input_b=None, input_d=0.0, measurement=None):
        # Scaling is internal only; public states use the caller's coordinates.
        scale = np.ones(b.size)
        if b.size:
            a, (scale, _) = matrix_balance(a, permute=False, separate=True)
        if input_b is None:
            input_b = np.zeros_like(b)
        if measurement is not None:
            measurement[:-2] *= scale
        return cls(a, b / scale, c * scale, d, scale, input_b / scale, input_d, measurement)

    @property
    def driven(self):
        return np.vstack((np.column_stack((self.a, self.b, self.input_b)), np.zeros((2, self.b.size + 2))))


class Modes(NamedTuple):
    poles: np.ndarray
    weights: np.ndarray
    basis: np.ndarray


def _modes(z, p, gain):
    # Unit-DC modal states obey x' = p (x - u), with output c @ x.
    if z.size >= p.size or np.any(p.real >= 0) or not gain:
        return None
    separation = p[:, None] - p
    np.fill_diagonal(separation, 1.0)
    scale = abs(p[:, None]) + abs(p)
    np.fill_diagonal(scale, 1.0)
    if np.any(np.prod(abs(separation) / scale, axis=1) < 1e-5):
        return None  # Ill-conditioned partial fractions.
    if np.any(abs(p[:, None] - z) <= 1e-12 * abs(p[:, None])):
        return None
    c = -gain * np.prod(p[:, None] - z, axis=1) / (p * np.prod(separation, axis=1))
    # Orthonormal basis of the comparator section c @ dx = 0.
    basis = np.linalg.qr(c.conj()[:, None], mode="complete")[0][:, 1:]
    return Modes(p, c, basis)


def _companion(num, den):
    # Rescale time before forming the companion matrix: raw s**n coefficients
    # are often tens of orders of magnitude apart at switching frequencies.
    n = den.degree()
    if not n:
        return np.zeros((0, 0)), np.zeros(0), np.zeros(0), num(0) / den(0)
    k = np.arange(n, 0, -1)
    coeff = den.coef / den.coef[-1]
    w = np.max(abs(coeff[:-1]) ** (1 / k)) or 1.0
    scale = w ** np.arange(n + 1)
    top = np.pad(num.coef, (0, n - num.degree())) * scale / (den.coef[-1] * scale[-1])
    bottom = coeff * scale / scale[-1]
    a = np.eye(n, k=1)
    a[-1] = -bottom[:-1]
    return w * a, w * np.eye(n)[-1], top[:-1] - top[-1] * bottom[:-1], top[-1]


def _sections(values):
    # Pair numerator and denominator independently: a lone real zero need not
    # have another real zero to share its section (SciPy's analog pairing can fail).
    real = sorted(values[values.imag == 0].real, key=abs, reverse=True)
    pairs = [(v, v.conjugate()) for v in values if v.imag > 0]
    pairs.extend(real[i : i + 2] for i in range(0, len(real), 2))
    # Keep a possible first-order section last so every section is proper.
    pairs.sort(key=lambda pair: (len(pair), abs(pair[0])), reverse=True)
    return [Polynomial(np.poly(pair).real[::-1]) for pair in pairs]


def _cascade(z, p, gain):
    # Keep repeated or tightly clustered poles in real sections. Never
    # expand the whole loop or split a repeated pole for partial fractions.
    from itertools import zip_longest

    a, b, c, d = np.zeros((0, 0)), np.zeros(0), np.zeros(0), 1.0
    for top, bottom in zip_longest(_sections(z), _sections(p), fillvalue=Polynomial([1.0])):
        # Scale each section to unit peak coefficient in normalized time.
        w = abs(bottom.coef[0]) ** (1 / max(1, bottom.degree())) or 1.0
        factor = Polynomial(abs(bottom.coef))(w) / Polynomial(abs(top.coef))(w)
        aa, bb, cc, dd = _companion(top * factor, bottom)
        gain /= factor
        a = np.block([[a, np.zeros((b.size, bb.size))], [np.outer(bb, c), aa]])
        b, c, d = np.r_[b, bb * d], np.r_[dd * c, cc], dd * d
    return Matrix.balanced(a, b, gain * c, gain * d)


@dataclass(frozen=True, eq=False, kw_only=True)
class Loop:
    """One real LTI circuit. Delay is the command-to-bridge transport time in seconds."""

    delay: float
    poles: np.ndarray = field(init=False)
    _system: Matrix | Modes = field(repr=False)
    _zpk: tuple | None = field(repr=False, default=None)

    @classmethod
    def from_state_space(
        cls, A: ArrayLike, B: ArrayLike, C: ArrayLike, D: float = 0.0, *, delay: float = 0.0
    ):
        """x' = Ax + Bu. Command +1 when Cx + Du is below the supplied drive."""
        a, b, c, d = _matrices(A, B, C, D, 1)
        return cls(_system=Matrix.balanced(a, b.ravel(), c.ravel(), d.item()), delay=delay)

    @classmethod
    def from_ports(cls, A: ArrayLike, B: ArrayLike, C: ArrayLike, D: ArrayLike, *, delay: float = 0.0):
        """Inputs [bridge, drive], outputs [comparator error, measurement]. Negative error commands +1."""
        a, b, c, d = _matrices(A, B, C, D, 2)
        system = Matrix.balanced(a, b[:, 0], c[0], d[0, 0], b[:, 1], d[0, 1], np.r_[c[1], d[1]])
        return cls(_system=system, delay=delay)

    @classmethod
    def from_zpk(cls, zeros: ArrayLike, poles: ArrayLike, gain: float, *, delay: float = 0.0):
        """Proper real feedback path before inversion and delay. Roots in rad/s."""
        z, p, k = _roots(zeros), _roots(poles), scalar(gain, "gain")
        if z.size > p.size:
            raise ValueError("feedback must be proper")
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            system = _modes(z, p, k) or _cascade(z, p, k)
        return cls(_system=system, delay=delay, _zpk=(z, p, k))

    def __post_init__(self):
        delay = scalar(self.delay, "delay")
        if delay < 0:
            raise ValueError("delay must be nonnegative")
        poles = np.linalg.eigvals(self._system.a) if self._zpk is None else self._zpk[1]
        poles.flags.writeable = False
        object.__setattr__(self, "delay", delay)
        object.__setattr__(self, "poles", poles)

    def response(self, frequency_hz: ArrayLike):
        """Complex bridge-to-comparator path with delay, without inversion."""
        f = real(frequency_hz, "frequency_hz")
        if np.any(f < 0):
            raise ValueError("frequency must be nonnegative")
        s = 2j * np.pi * f
        if self._zpk is not None:
            z, p, k = self._zpk
            value = k * np.prod(s[..., None] - z, axis=-1) / np.prod(s[..., None] - p, axis=-1)
        else:
            m = self._system
            # Bound the dense resolvent workspace for wide harmonic sweeps.
            value = np.empty(f.shape, complex)
            block = max(1, (1 << 20) // m.a.size)
            eye = np.eye(m.b.size)
            for i in range(0, f.size, block):
                frequencies = np.ravel(s)[i : i + block]
                state = np.linalg.solve(frequencies[:, None, None] * eye - m.a, m.b)
                value.flat[i : i + block] = np.sum(state * m.c, axis=-1) + m.d
        return value * np.exp(-s * self.delay)


def _matrices(A, B, C, D, ports):
    a, b, c, d = (real(x, name).copy() for x, name in zip((A, B, C, D), "ABCD"))
    n = a.shape[0] if a.ndim == 2 else 0
    if a.shape != (n, n):
        raise ValueError("A must be square")
    if ports == 1:
        if b.ndim == 1:
            b = b[:, None]
        if c.ndim == 1:
            c = c[None, :]
        if not d.ndim:
            d = d.reshape(1, 1)
    for name, x, shape in (("B", b, (n, ports)), ("C", c, (ports, n)), ("D", d, (ports, ports))):
        if x.shape != shape:
            raise ValueError(f"expected {name} with shape {shape}")
    return a, b, c, d


@dataclass(frozen=True)
class Tone:
    """Continuous additive drive: amplitude * sin(2π frequency_hz t + phase_rad)."""

    frequency_hz: float
    amplitude: float
    phase_rad: float = 0.0

    def __post_init__(self):
        for name in ("frequency_hz", "amplitude", "phase_rad"):
            object.__setattr__(self, name, scalar(getattr(self, name), name))
        if self.frequency_hz <= 0:
            raise ValueError("tone frequency must be positive")


@dataclass(frozen=True, eq=False)
class State:
    """Immediately after an event: physical or modal x, bridge, applied drive, future toggles.

    on_edge marks a comparator decision at this exact instant. The error is
    then zero by definition, whatever its rounded value.
    """

    loop: Loop = field(repr=False)
    x: np.ndarray
    bridge: int = 1
    drive: float = 0.0
    pending_s: np.ndarray = field(default_factory=lambda: np.empty(0))
    tones: tuple[Tone, ...] = ()
    on_edge: bool = False
