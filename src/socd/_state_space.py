"""Real single-input, single-output systems shared by the analysis backends."""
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

    @classmethod
    def balanced(cls, a, b, c, d, input_b=None, input_d=-1.):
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

    def coefficients(self):
        # Expand C adj(sI-A) B by the characteristic-polynomial recurrence.
        # Unlike subtracting two determinants this preserves small numerators.
        den = np.poly(self.a)[::-1]
        num = self.d * den
        v = self.b
        for j in reversed(range(v.size)):
            num[j] += self.c @ v
            if j:
                v = self.a @ v + den[j] * self.b
        return num, den
