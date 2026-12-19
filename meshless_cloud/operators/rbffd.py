"""Scale-normalized polyharmonic-spline RBF-FD weights."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from meshless_cloud.geometry.base import FloatArray

OperatorName = Literal["dx", "dy", "dxx", "dxy", "dyy", "laplacian"]


@dataclass(frozen=True)
class WeightResult:
    weights: NDArray[np.float64]
    operator: OperatorName
    method_id: str
    scale: float
    condition_number: float
    reproduction_residual: float
    augmented_matrix: NDArray[np.float64]


class HasWeights(Protocol):
    weights: NDArray[np.float64]


def polynomial_powers(degree: int) -> tuple[tuple[int, int], ...]:
    if degree < 0:
        raise ValueError("polynomial_degree must be nonnegative")
    return tuple(
        (x_power, total - x_power) for total in range(degree + 1) for x_power in range(total + 1)
    )


def polynomial_matrix(points: FloatArray, degree: int) -> NDArray[np.float64]:
    powers = polynomial_powers(degree)
    x, y = points[:, 0], points[:, 1]
    return np.column_stack([x**a * y**b for a, b in powers]).astype(np.float64)


def polynomial_rhs(degree: int, operator: OperatorName) -> NDArray[np.float64]:
    values: list[float] = []
    for a, b in polynomial_powers(degree):
        if operator == "dx":
            values.append(1.0 if (a, b) == (1, 0) else 0.0)
        elif operator == "dy":
            values.append(1.0 if (a, b) == (0, 1) else 0.0)
        elif operator == "dxx":
            values.append(2.0 if (a, b) == (2, 0) else 0.0)
        elif operator == "dxy":
            values.append(1.0 if (a, b) == (1, 1) else 0.0)
        elif operator == "dyy":
            values.append(2.0 if (a, b) == (0, 2) else 0.0)
        elif operator == "laplacian":
            values.append(2.0 if (a, b) in {(2, 0), (0, 2)} else 0.0)
        else:
            raise ValueError(f"unsupported operator: {operator}")
    return np.asarray(values, dtype=np.float64)


def _rbf_rhs(points: FloatArray, operator: OperatorName, order: int) -> FloatArray:
    x, y = points[:, 0], points[:, 1]
    radius = np.hypot(x, y)
    radial_factor = np.where(radius > 0.0, radius ** (order - 2), 0.0)
    if operator == "dx":
        return -order * x * radial_factor
    if operator == "dy":
        return -order * y * radial_factor
    second_radial_factor = np.zeros_like(radius)
    nonzero = radius > 0.0
    second_radial_factor[nonzero] = radius[nonzero] ** (order - 4)
    if operator == "dxx":
        return order * radial_factor + order * (order - 2) * x * x * second_radial_factor
    if operator == "dxy":
        return order * (order - 2) * x * y * second_radial_factor
    if operator == "dyy":
        return order * radial_factor + order * (order - 2) * y * y * second_radial_factor
    if operator == "laplacian":
        return order * order * radial_factor
    raise ValueError(f"unsupported operator: {operator}")


def _operator_order(operator: OperatorName) -> int:
    return 1 if operator in {"dx", "dy"} else 2


def compute_rbffd_weights(
    center: FloatArray,
    stencil_xyz: FloatArray,
    operator: OperatorName,
    *,
    phs_order: int = 5,
    polynomial_degree: int = 3,
) -> WeightResult:
    return compute_rbffd_weights_many(
        center,
        stencil_xyz,
        (operator,),
        phs_order=phs_order,
        polynomial_degree=polynomial_degree,
    )[operator]


def compute_rbffd_weights_many(
    center: FloatArray,
    stencil_xyz: FloatArray,
    operators: Sequence[OperatorName],
    *,
    phs_order: int = 5,
    polynomial_degree: int = 3,
) -> dict[OperatorName, WeightResult]:
    """Construct several operators with one augmented-matrix factorization."""

    requested = tuple(operators)
    if not requested or len(set(requested)) != len(requested):
        raise ValueError("operators must be a nonempty unique sequence")
    if phs_order < 3 or phs_order % 2 == 0:
        raise ValueError("phs_order must be an odd integer at least 3")
    points = np.asarray(stencil_xyz, dtype=np.float64)
    centre = np.asarray(center, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or centre.shape != (3,):
        raise ValueError("center and stencil_xyz must have shapes (3,) and (N, 3)")
    distances = np.linalg.norm(points[:, :2] - centre[:2], axis=1)
    scale = float(np.max(distances))
    if scale <= 0.0:
        raise ValueError("stencil must contain a point distinct from the center")
    normalized = (points - centre) / scale
    polynomial = polynomial_matrix(normalized, polynomial_degree)
    if len(points) < polynomial.shape[1]:
        raise ValueError("stencil has fewer nodes than polynomial basis functions")
    phi = cdist(normalized[:, :2], normalized[:, :2]) ** phs_order
    basis_size = polynomial.shape[1]
    augmented = np.block(
        [
            [phi, polynomial],
            [polynomial.T, np.zeros((basis_size, basis_size), dtype=np.float64)],
        ]
    )
    polynomial_right_hand_sides = {
        operator: polynomial_rhs(polynomial_degree, operator) for operator in requested
    }
    right_hand_sides = np.column_stack(
        [
            np.concatenate(
                (
                    _rbf_rhs(normalized, operator, phs_order),
                    polynomial_right_hand_sides[operator],
                )
            )
            for operator in requested
        ]
    )
    solutions = solve(augmented, right_hand_sides, assume_a="sym")
    condition_number = float(np.linalg.cond(augmented))
    results: dict[OperatorName, WeightResult] = {}
    for column, operator in enumerate(requested):
        normalized_weights = solutions[: len(points), column]
        weights = normalized_weights / scale ** _operator_order(operator)
        reproduction_residual = float(
            np.max(
                np.abs(polynomial.T @ normalized_weights - polynomial_right_hand_sides[operator])
            )
        )
        results[operator] = WeightResult(
            weights=np.asarray(weights, dtype=np.float64),
            operator=operator,
            method_id=f"phs{phs_order}-poly{polynomial_degree}-rbffd",
            scale=scale,
            condition_number=condition_number,
            reproduction_residual=reproduction_residual,
            augmented_matrix=augmented,
        )
    return results


def apply_weights(result: HasWeights, values: FloatArray) -> float:
    data = np.asarray(values, dtype=np.float64)
    if data.shape != result.weights.shape:
        raise ValueError("values must match the weight vector shape")
    return float(result.weights @ data)
