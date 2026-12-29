"""Reproduce the fitted test fixtures: uv run --locked python -m experiments.fit_loops"""

from pathlib import Path

import numpy as np
from numpy.polynomial.polynomial import polyval

from experiments.reference_loops import reconstructed


def samples(name):
    path = Path(__file__).with_name("data") / name
    return np.loadtxt(path, delimiter=",", skiprows=1, unpack=True)


MAG = samples("loop_db.csv")
IDLE = samples("idle_deg.csv")
LOW = samples("duty10_deg.csv")


def errors(parameters, column):
    """Magnitude and harmonic phase residuals for one column of the digitized plots."""
    num, den, delay = reconstructed(parameters)

    def response(khz):
        s = 2j * np.pi * 1000 * khz
        return -polyval(s, num) / polyval(s, den) * np.exp(-s * delay)

    def phase_error(khz, degrees, duty):
        n = np.arange(1, 201)
        weights = (1 - np.cos(2 * np.pi * duty * n)) / n
        edge = np.sum(response(np.outer(khz, n)) * weights, axis=1)
        return (np.angle(edge, deg=True) - degrees + 180) % 360 - 180

    # The plotted loop gain includes a constant modulator gain; fit its dB offset.
    db = 20 * np.log10(abs(response(MAG[0]))) - MAG[column]
    residuals = [db - db.mean(), phase_error(IDLE[0], IDLE[column], 0.5)]
    if column != 3:  # The Ncore white paper does not label the individual duties.
        residuals.append(phase_error(*LOW[2 * column - 2:2 * column], 0.1))
    return residuals


def fit():
    from scipy.optimize import least_squares

    seeds = {
        "AES_FIRST": [14.4, 14, 60, 0.7, 70, 1.2, 35, 900, 115],
        "AES_SECOND": [14.4, 4, 60, 0.7, 70, 1.2, 35, 900, 80, 3000],
        "NCORE": [13.5, 4, 36, 2, 68, 3, 22, 500, 150],
    }
    for column, (name, seed) in enumerate(seeds.items(), 1):
        def objective(log_params, col=column):
            parts = errors(np.exp(log_params), col)
            return np.concatenate([r / scale for r, scale in zip(parts, (0.2, 1, 0.5))])

        result = least_squares(objective, np.log(seed))
        if not result.success:
            raise RuntimeError(result.message)
        params = np.exp(result.x)
        print(name, params)
        print("RMS (dB, degrees):", [round(float(np.sqrt(np.mean(r**2))), 3)
                                     for r in errors(params, column)])


if __name__ == "__main__":
    fit()
