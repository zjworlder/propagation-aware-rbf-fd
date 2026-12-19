"""Evaluator-side manufactured data for the topology comparison."""

import numpy as np
from numpy.polynomial import Chebyshev, Polynomial

LOADS = tuple(
    (mode, component, radial_degree)
    for mode in range(6, 10)
    for component in ("cos", "sin")
    for radial_degree in range(4)
)


def envelope_and_argument(domain, s):
    inner_s = {"disk": 0.0, "annulus": 0.09}[domain]
    shifted = (2 * s - (1 + inner_s)) / (1 - inner_s)
    boundary = 1 - s
    if domain == "annulus":
        boundary = boundary * (s - inner_s) / ((1 - inner_s) ** 2 / 4)
    else:
        # This common factor separates the disk radial span from the exposed
        # (1 - s**3) envelope while preserving the common sup norm bound.
        boundary = boundary * (1 + s**3) / 2
    return boundary / 8, shifted


def evaluate_fields(domain, xy):
    """Return exact Dirichlet fields and interior -Laplacian right-hand sides."""
    xy = np.asarray(xy, dtype=float)
    if xy.ndim != 2 or xy.shape[1] not in (2, 3):
        raise ValueError("Expected planar point coordinates")
    if not np.isfinite(xy).all() or (xy.shape[1] == 3 and np.any(xy[:, 2] != 0)):
        raise ValueError("Invalid planar point coordinates")
    x, y = xy[:, :2].T
    s = x * x + y * y
    z = x + 1j * y
    harmonics = {m: z**m for m in range(6, 10)}
    envelope, shifted = envelope_and_argument(domain, s)
    polynomial_envelope, polynomial_argument = envelope_and_argument(domain, Polynomial([0, 1]))
    basis = tuple(Chebyshev.basis(j) for j in range(4))
    profiles = tuple(
        polynomial_envelope * t.convert(kind=Polynomial)(polynomial_argument) for t in basis
    )
    truth = np.empty((len(xy), len(LOADS)))
    source = np.empty_like(truth)
    for column, (m, component, j) in enumerate(LOADS):
        harmonic = harmonics[m].real if component == "cos" else harmonics[m].imag
        h = profiles[j]
        truth[:, column] = envelope * basis[j](shifted) * harmonic
        source[:, column] = -4 * ((m + 1) * h.deriv()(s) + s * h.deriv(2)(s)) * harmonic
    return truth, source
