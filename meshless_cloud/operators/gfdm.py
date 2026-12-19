"""Independent weighted-polynomial GFDM differentiation weights."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.linalg import solve

from meshless_cloud.geometry.base import FloatArray
from meshless_cloud.operators.rbffd import (
    OperatorName,
    WeightResult,
    polynomial_matrix,
    polynomial_rhs,
)


def compute_gfdm_weights(
    center: FloatArray,
    stencil_xyz: FloatArray,
    operator: OperatorName,
    *,
    polynomial_degree: int = 3,
) -> WeightResult:
    return compute_gfdm_weights_many(
        center,
        stencil_xyz,
        (operator,),
        polynomial_degree=polynomial_degree,
    )[operator]


def compute_gfdm_weights_many(
    center: FloatArray,
    stencil_xyz: FloatArray,
    operators: Sequence[OperatorName],
    *,
    polynomial_degree: int = 3,
) -> dict[OperatorName, WeightResult]:
    """Construct several GFDM operators with one moment-matrix factorization."""

    requested = tuple(operators)
    if not requested or len(set(requested)) != len(requested):
        raise ValueError("operators must be a nonempty unique sequence")
    points = np.asarray(stencil_xyz, dtype=np.float64)
    centre = np.asarray(center, dtype=np.float64)
    distances = np.linalg.norm(points[:, :2] - centre[:2], axis=1)
    scale = float(np.max(distances))
    if scale <= 0.0:
        raise ValueError("stencil must contain a point distinct from the center")
    normalized = (points - centre) / scale
    polynomial = polynomial_matrix(normalized, polynomial_degree)
    if len(points) < polynomial.shape[1]:
        raise ValueError("stencil has fewer nodes than polynomial basis functions")
    radial = np.linalg.norm(normalized[:, :2], axis=1)
    diagonal = np.exp(-((radial / 0.75) ** 2))
    weighted_moment = polynomial.T @ (diagonal[:, None] * polynomial)
    right_hand_sides = np.column_stack(
        [polynomial_rhs(polynomial_degree, operator) for operator in requested]
    )
    multipliers = solve(weighted_moment, right_hand_sides, assume_a="sym")
    normalized_weights = diagonal[:, None] * (polynomial @ multipliers)
    condition_number = float(np.linalg.cond(weighted_moment))
    results: dict[OperatorName, WeightResult] = {}
    for column, operator in enumerate(requested):
        operator_weights = normalized_weights[:, column]
        differential_order = 1 if operator in {"dx", "dy"} else 2
        weights = operator_weights / scale**differential_order
        rhs = right_hand_sides[:, column]
        residual = float(np.max(np.abs(polynomial.T @ operator_weights - rhs)))
        results[operator] = WeightResult(
            weights=np.asarray(weights, dtype=np.float64),
            operator=operator,
            method_id="gfdm-weighted-polynomial",
            scale=scale,
            condition_number=condition_number,
            reproduction_residual=residual,
            augmented_matrix=weighted_moment,
        )
    return results
