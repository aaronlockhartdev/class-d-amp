"""Real linear dynamics shared by the analysis backends."""
from typing import NamedTuple

import numpy as np


class Matrix(NamedTuple):
    # The caller's state is scale * internal state (a change of units only).
    a: np.ndarray
    b: np.ndarray
    c: np.ndarray
    d: float
    scale: np.ndarray
    dc_ok: bool
    input_b: np.ndarray
    input_d: float
    measurement: np.ndarray | None = None

    @classmethod
    def balanced(cls, a, b, c, d, input_b=None, input_d=0.):
        from scipy.linalg import matrix_balance

        if input_b is None:
            input_b = np.zeros_like(b)
        if not b.size:
            return cls(a, b, c, d, b, True, input_b, input_d)
        a, (scale, _) = matrix_balance(a, permute=False, separate=True)
        b, c = b / scale, c * scale
        # A periodic state requires A mean(x) = -B mean(u).
        dc_ok = np.linalg.matrix_rank(a) == b.size
        if not dc_ok:
            residual = a @ np.linalg.lstsq(a, b, rcond=None)[0] - b
            dc_ok = np.linalg.norm(residual) <= 1e-10 * np.linalg.norm(b)
        input_b = input_b / scale
        for array in (a, b, c, scale, input_b):
            array.flags.writeable = False
        return cls(a, b, c, d, scale, dc_ok, input_b, input_d)

    @property
    def driven(self):
        # Two held inputs: bridge level and independent external voltage.
        return np.vstack((np.column_stack((self.a, self.b, self.input_b)), np.zeros((2, self.b.size + 2))))

    @property
    def augmented(self):
        return np.vstack((np.column_stack((self.a, self.b)), np.zeros(self.b.size + 1)))

    def factors(self):
        """Finite transmission zeros from the system pencil, poles from A."""
        from scipy.linalg import eigvals

        poles = np.linalg.eigvals(self.a)
        gain = self.d
        degree = poles.size
        if not gain:
            # The first nonzero Markov parameter C A^k B gives both the gain
            # and relative degree. Use exact dyadic arithmetic for cancellations.
            def integers(x):
                ratios = [v.as_integer_ratio() for v in x.flat]
                scale = max(q for _, q in ratios)
                values = np.array([p * (scale // q) for p, q in ratios], dtype=object)
                return values.reshape(x.shape), scale

            a, sa = integers(self.a)
            v, sv = integers(self.b)
            c, sc = integers(self.c)
            while degree:
                degree -= 1
                gain = (c @ v) / (sc * sv)
                if gain:
                    break
                v, sv = a @ v, sa * sv
        if not degree:
            return np.empty(0), poles, gain
        # Normalize time and the input and output units independently.
        w = np.max(abs(self.a)) or 1.
        b = np.max(abs(self.b)) or 1.
        pencil = np.column_stack((self.a / w, self.b / b))
        out = np.r_[self.c, self.d * w / b]
        pencil = np.vstack((pencil, out / np.max(abs(out))))
        identity = np.eye(poles.size + 1)
        identity[-1, -1] = 0.
        zeros = eigvals(pencil, identity)
        # Infinite eigenvalues can appear as large finite pairs after roundoff.
        zeros = zeros[np.argsort(abs(zeros))[:degree]]
        if not np.isfinite(zeros).all():
            raise np.linalg.LinAlgError("cannot resolve the finite transmission zeros")
        return zeros * w, poles, gain


def realizations(A, B, C, D, *, ports):
    """Broadcast continuous-time systems; the batch axis is never a port axis."""
    from .settings import _real_array

    a, b, c, d = (_real_array(x, name).copy() for x, name in zip((A, B, C, D), "ABCD"))
    if a.ndim not in (2, 3) or a.shape[-2] != a.shape[-1]:
        raise ValueError("expected square A with optional leading batch axis")
    n = a.shape[-1]
    if ports == 1:
        if b.shape[-2:] != (n, 1):
            b = b[..., None]
        if c.shape[-2:] != (1, n):
            c = np.expand_dims(c, -2) if c.ndim else c
        if d.ndim <= 1:
            d = d[..., None, None]
    for name, x, shape in (("B", b, (n, ports)), ("C", c, (ports, n)), ("D", d, (ports, ports))):
        if x.ndim not in (2, 3) or x.shape[-2:] != shape:
            raise ValueError(f"expected {name} with shape {shape} and optional leading batch axis")
    batch = np.broadcast_shapes(*(x.shape[:-2] for x in (a, b, c, d)))
    rows = (np.broadcast_to(x, (batch or (1,)) + x.shape[-2:]) for x in (a, b, c, d))
    systems = []
    for a, b, c, d in zip(*rows, strict=True):
        if ports == 2:
            system = Matrix.balanced(a, b[:, 0], c[0], d[0, 0], b[:, 1], d[0, 1])
            measurement = np.r_[c[1] * system.scale, d[1]]
            measurement.flags.writeable = False
            system = system._replace(measurement=measurement)
        else:
            system = Matrix.balanced(a, b[:, 0], c[0], d[0, 0])
        systems.append(system)
    return tuple(systems), bool(batch)
