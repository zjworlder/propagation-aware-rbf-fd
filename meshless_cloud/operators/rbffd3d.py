"""True three-dimensional RMS-normalized PHS5 RBF-FD weights."""

from __future__ import annotations

from collections.abc import Sequence
from math import factorial

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import LinAlgError, solve
from scipy.spatial.distance import cdist

from meshless_cloud.operators.rbffd_nd import LocalStencilError, LocalWeights

_SUPPORTED_OPERATORS = frozenset(
    {
        "identity",
        "dx",
        "dy",
        "dz",
        "dxx",
        "dxy",
        "dxz",
        "dyy",
        "dyz",
        "dzz",
        "laplacian",
    }
)
_FIRST = {"dx": 0, "dy": 1, "dz": 2}
_SECOND = {
    "dxx": (0, 0),
    "dxy": (0, 1),
    "dxz": (0, 2),
    "dyy": (1, 1),
    "dyz": (1, 2),
    "dzz": (2, 2),
}


def polynomial_powers(degree: int) -> tuple[tuple[int, int, int], ...]:
    """Return all 3D total-degree powers in a fixed graded order."""

    return tuple(
        (a, b, total - a - b)
        for total in range(degree + 1)
        for a in range(total + 1)
        for b in range(total - a + 1)
    )


def _polynomial_matrix(points: NDArray[np.float64], degree: int) -> NDArray[np.float64]:
    x, y, z = points.T
    return np.column_stack([x**a * y**b * z**c for a, b, c in polynomial_powers(degree)]).astype(
        np.float64
    )


def _operator_order(operator: str) -> int:
    if operator == "identity":
        return 0
    if operator in _FIRST:
        return 1
    return 2


def _derivative_multi_index(operator: str) -> tuple[int, int, int] | None:
    if operator == "identity":
        return (0, 0, 0)
    if operator in _FIRST:
        value = [0, 0, 0]
        value[_FIRST[operator]] = 1
        return tuple(value)  # type: ignore[return-value]
    if operator in _SECOND:
        value = [0, 0, 0]
        i, j = _SECOND[operator]
        value[i] += 1
        value[j] += 1
        return tuple(value)  # type: ignore[return-value]
    return None


def _polynomial_rhs(degree: int, operator: str) -> NDArray[np.float64]:
    derivative = _derivative_multi_index(operator)
    values: list[float] = []
    for powers in polynomial_powers(degree):
        if operator == "laplacian":
            values.append(2.0 if powers in {(2, 0, 0), (0, 2, 0), (0, 0, 2)} else 0.0)
        elif powers == derivative:
            values.append(float(np.prod([factorial(value) for value in powers])))
        else:
            values.append(0.0)
    return np.asarray(values, dtype=np.float64)


def _rbf_rhs(points: NDArray[np.float64], operator: str) -> NDArray[np.float64]:
    radius = np.linalg.norm(points, axis=1)
    if operator == "identity":
        return radius**5
    if operator in _FIRST:
        return -5.0 * points[:, _FIRST[operator]] * radius**3
    if operator in _SECOND:
        i, j = _SECOND[operator]
        if i == j:
            return 5.0 * radius**3 + 15.0 * points[:, i] ** 2 * radius
        return 15.0 * points[:, i] * points[:, j] * radius
    if operator == "laplacian":
        return 30.0 * radius**3
    raise ValueError(f"unsupported operator: {operator}")


def compute_weights_3d(
    center: NDArray[np.float64],
    points: NDArray[np.float64],
    operators: Sequence[str],
    *,
    degree: int,
    phs_order: int = 5,
) -> dict[str, LocalWeights]:
    """Compute true-3D physical-unit operators from one augmented solve."""

    requested = tuple(operators)
    if not requested or len(set(requested)) != len(requested):
        raise ValueError("operators must be a nonempty unique sequence")
    unsupported = sorted(set(requested) - _SUPPORTED_OPERATORS)
    if unsupported:
        raise ValueError(f"unsupported three-dimensional operators: {unsupported}")
    if not isinstance(degree, int) or isinstance(degree, bool) or degree < 0:
        raise ValueError("degree must be a nonnegative integer")
    required_degree = max(_operator_order(operator) for operator in requested)
    if degree < required_degree:
        raise ValueError(f"degree must be at least {required_degree} for requested operators")
    if phs_order != 5:
        raise ValueError("phs_order must be 5 for the three-dimensional kernel")

    query = np.asarray(center, dtype=np.float64)
    stencil = np.asarray(points, dtype=np.float64)
    if query.shape != (3,) or stencil.ndim != 2 or stencil.shape[1] != 3:
        raise ValueError("center and points must have shapes (3,) and (k, 3)")
    if not np.all(np.isfinite(query)) or not np.all(np.isfinite(stencil)):
        raise ValueError("center and points must contain only finite coordinates")
    offsets = stencil - query
    scale = float(np.sqrt(np.mean(np.sum(offsets * offsets, axis=1)))) if len(stencil) else 0.0
    if not np.isfinite(scale) or scale <= 0.0:
        raise LocalStencilError("local stencil RMS scale must be positive")
    normalized = offsets / scale
    polynomial = _polynomial_matrix(normalized, degree)
    basis_size = polynomial.shape[1]
    if len(stencil) < basis_size:
        raise LocalStencilError(
            f"local stencil has {len(stencil)} points but needs at least {basis_size}"
        )
    if np.linalg.matrix_rank(polynomial) != basis_size:
        raise LocalStencilError("local stencil is not polynomially unisolvent")

    phi = cdist(normalized, normalized) ** 5
    augmented = np.block(
        [
            [phi, polynomial],
            [polynomial.T, np.zeros((basis_size, basis_size), dtype=np.float64)],
        ]
    )
    polynomial_rhs = {operator: _polynomial_rhs(degree, operator) for operator in requested}
    right_hand_sides = np.column_stack(
        [
            np.concatenate((_rbf_rhs(normalized, operator), polynomial_rhs[operator]))
            for operator in requested
        ]
    )
    try:
        solutions = solve(augmented, right_hand_sides, assume_a="sym", check_finite=True)
    except LinAlgError as exc:
        raise LocalStencilError("local augmented weight system is singular") from exc
    if not np.all(np.isfinite(solutions)):
        raise LocalStencilError("local augmented weight solution is nonfinite")

    results: dict[str, LocalWeights] = {}
    for column, operator in enumerate(requested):
        normalized_weights = solutions[: len(stencil), column]
        weights = normalized_weights / scale ** _operator_order(operator)
        residual = float(
            np.max(np.abs(polynomial.T @ normalized_weights - polynomial_rhs[operator]))
        )
        if not np.all(np.isfinite(weights)) or not np.isfinite(residual):
            raise LocalStencilError("local weight result is nonfinite")
        results[operator] = LocalWeights(
            weights=np.asarray(weights, dtype=np.float64),
            scale=scale,
            augmented_matrix=augmented,
            solution=np.asarray(solutions[:, column], dtype=np.float64),
            reproduction_residual=residual,
        )
    return results


__all__ = ["compute_weights_3d", "polynomial_powers"]
