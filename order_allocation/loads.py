"""Analytic Dirichlet Poisson family, shared by both fixed parents and all arms."""

import numpy as np


def evaluate(xy, loads):
    """Return exact solution and (-Laplacian) source, as (points, loads)."""
    pts = np.asarray(xy, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("expected planar point array")
    x, y = pts.T
    boundary = 1 - x * x - y * y
    sol = []
    rhs = []
    for load in loads:
        theta, k, beta, phase = [load[key] for key in ("theta", "k", "beta", "phase")]
        a, b = np.cos(theta), np.sin(theta)
        t = a * x + b * y
        v = -b * x + a * y
        h = k * t + beta * v * v + phase
        c, s = np.cos(h), np.sin(h)
        sol.append(boundary * c)
        rhs.append(
            4 * c
            - 4 * (k * t + 2 * beta * v * v) * s
            + boundary * ((k * k + 4 * beta * beta * v * v) * c + 2 * beta * s)
        )
    return np.column_stack(sol), np.column_stack(rhs)
