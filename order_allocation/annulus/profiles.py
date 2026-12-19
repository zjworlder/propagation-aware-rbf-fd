"""Prospectively specified analytic annulus loads for the frozen order policy."""

import numpy as np
from numpy.polynomial.chebyshev import Chebyshev

LOADS = tuple((m, phase, j) for m in (6, 7, 8, 9) for phase in ("cos", "sin") for j in range(4))
INNER_SQUARED = 0.09


CALIBRATION = tuple((m, phase, 3) for m in (6, 7) for phase in ("cos", "sin"))
TRANSFER = tuple((m, phase, j) for m in (10, 11) for phase in ("cos", "sin") for j in (2, 3))


def high_index_calibration(points):
    return evaluate_fields("annulus", points, CALIBRATION)


def angular_transfer(points):
    return evaluate_fields("annulus", points, TRANSFER)


def evaluate_fields(domain, points, loads=LOADS):
    if domain != "annulus":
        raise ValueError("These profiles require an annulus")
    x = np.asarray(points, dtype=float)
    if x.ndim != 2 or x.shape[1] not in (2, 3) or not np.isfinite(x).all():
        raise ValueError("Invalid test coordinates")
    s = np.sum(x[:, :2] ** 2, axis=1)
    a = INNER_SQUARED
    width = 1 - a
    t = (2 * s - 1 - a) / width
    slope = 2 / width
    bubble = (1 - s) * (s - a) / (2 * width * width)
    bubble_prime = (1 + a - 2 * s) / (2 * width * width)
    bubble_second = -1 / (width * width)
    sine = np.sin(np.pi * t)
    cosine = np.cos(np.pi * t)
    g = 1 + sine / 8
    g1 = np.pi * cosine / 8
    g2 = -(np.pi**2) * sine / 8
    radial = []
    for j in range(4):
        polynomial = Chebyshev.basis(j)
        v = polynomial(t)
        v1 = polynomial.deriv()(t)
        v2 = polynomial.deriv(2)(t)
        p = v * g
        dp = slope * (v1 * g + v * g1)
        ddp = slope**2 * (v2 * g + 2 * v1 * g1 + v * g2)
        radial.append(
            (
                bubble * p,
                bubble_prime * p + bubble * dp,
                bubble_second * p + 2 * bubble_prime * dp + bubble * ddp,
            )
        )
    z = x[:, 0] + 1j * x[:, 1]
    harmonic = {m: z**m for m, _, _ in loads}
    values = []
    forcing = []
    for m, phase, j in loads:
        mshape = harmonic[m].real if phase == "cos" else harmonic[m].imag
        h, h1, h2 = radial[j]
        values.append(h * mshape)
        forcing.append(-4 * ((m + 1) * h1 + s * h2) * mshape)
    return np.column_stack(values), np.column_stack(forcing)
