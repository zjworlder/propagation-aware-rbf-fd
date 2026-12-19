"""Shared RMS-normalized PHS RBF-FD weights for Route B."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import LinAlgError, solve
from scipy.spatial.distance import cdist

if TYPE_CHECKING:
    from meshless_cloud.operators.local_metric import LocalAffine

OperatorName = Literal["identity", "dx", "dy", "dxx", "dxy", "dyy", "laplacian"]
_SUPPORTED_OPERATORS = frozenset({"identity", "dx", "dy", "dxx", "dxy", "dyy", "laplacian"})


class LocalStencilError(ValueError):
    """Raised when a requested local stencil cannot define the weight system."""


@dataclass(frozen=True)
class LocalWeights:
    weights: NDArray[np.float64]
    scale: float
    augmented_matrix: NDArray[np.float64]
    solution: NDArray[np.float64]
    reproduction_residual: float


def _polynomial_powers(degree: int) -> tuple[tuple[int, int], ...]:
    return tuple(
        (x_power, total - x_power) for total in range(degree + 1) for x_power in range(total + 1)
    )


def _polynomial_matrix(points: NDArray[np.float64], degree: int) -> NDArray[np.float64]:
    x, y = points[:, 0], points[:, 1]
    return np.column_stack([x**a * y**b for a, b in _polynomial_powers(degree)]).astype(np.float64)


def _operator_order(operator: str) -> int:
    if operator == "identity":
        return 0
    if operator in {"dx", "dy"}:
        return 1
    return 2


def _polynomial_rhs(degree: int, operator: str) -> NDArray[np.float64]:
    values: list[float] = []
    for a, b in _polynomial_powers(degree):
        if operator == "identity":
            values.append(1.0 if (a, b) == (0, 0) else 0.0)
        elif operator == "dx":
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
        else:  # guarded by compute_weights
            raise ValueError(f"unsupported operator: {operator}")
    return np.asarray(values, dtype=np.float64)


def _rbf_rhs(
    normalized_points: NDArray[np.float64], operator: str, phs_order: int
) -> NDArray[np.float64]:
    x, y = normalized_points[:, 0], normalized_points[:, 1]
    radius = np.hypot(x, y)
    if operator == "identity":
        return radius**phs_order
    radial = np.where(radius > 0.0, radius ** (phs_order - 2), 0.0)
    if operator == "dx":
        return -phs_order * x * radial
    if operator == "dy":
        return -phs_order * y * radial
    second_radial = np.where(radius > 0.0, radius ** (phs_order - 4), 0.0)
    if operator == "dxx":
        return phs_order * radial + phs_order * (phs_order - 2) * x * x * second_radial
    if operator == "dxy":
        return phs_order * (phs_order - 2) * x * y * second_radial
    if operator == "dyy":
        return phs_order * radial + phs_order * (phs_order - 2) * y * y * second_radial
    if operator == "laplacian":
        return phs_order * phs_order * radial
    raise ValueError(f"unsupported operator: {operator}")


def _polynomial_gradient(points: NDArray[np.float64], degree: int) -> NDArray[np.float64]:
    gradients = np.zeros((len(points), len(_polynomial_powers(degree)), 2))
    x, y = points[:, 0], points[:, 1]
    for column, (a, b) in enumerate(_polynomial_powers(degree)):
        if a:
            gradients[:, column, 0] = a * x ** (a - 1) * y**b
        if b:
            gradients[:, column, 1] = b * x**a * y ** (b - 1)
    return gradients


def _rbf_rhs_gradient(points: NDArray[np.float64], operator: str) -> NDArray[np.float64]:
    x, y = points[:, 0], points[:, 1]
    radius = np.hypot(x, y)
    gradient = np.zeros_like(points)
    if operator == "identity":
        return 5.0 * radius[:, None] ** 3 * points
    if operator == "dx":
        gradient[:, 0] = -5.0 * radius**3
        gradient -= 15.0 * (x * radius)[:, None] * points
        return gradient
    if operator == "dy":
        gradient[:, 1] = -5.0 * radius**3
        gradient -= 15.0 * (y * radius)[:, None] * points
        return gradient
    inverse_radius_points = np.zeros_like(points)
    nonzero = radius > 0.0
    inverse_radius_points[nonzero] = points[nonzero] / radius[nonzero, None]
    if operator == "dxx":
        gradient = 15.0 * radius[:, None] * points
        gradient[:, 0] += 30.0 * x * radius
        gradient += 15.0 * x[:, None] ** 2 * inverse_radius_points
        return gradient
    if operator == "dxy":
        gradient[:, 0] = 15.0 * radius * y
        gradient[:, 1] = 15.0 * radius * x
        gradient += 15.0 * (x * y)[:, None] * inverse_radius_points
        return gradient
    if operator == "dyy":
        gradient = 15.0 * radius[:, None] * points
        gradient[:, 1] += 30.0 * y * radius
        gradient += 15.0 * y[:, None] ** 2 * inverse_radius_points
        return gradient
    if operator == "laplacian":
        return 75.0 * radius[:, None] * points
    raise ValueError(f"unsupported operator: {operator}")


def compute_weights(
    center: NDArray[np.float64],
    points: NDArray[np.float64],
    operators: Sequence[str],
    *,
    degree: int,
    phs_order: int = 5,
    affine: LocalAffine | None = None,
) -> dict[str, LocalWeights]:
    """Compute multiple physical-unit operators from one local factorization."""

    requested = tuple(operators)
    if not requested or len(set(requested)) != len(requested):
        raise ValueError("operators must be a nonempty unique sequence")
    query = np.asarray(center, dtype=np.float64)
    stencil = np.asarray(points, dtype=np.float64)
    if affine is not None:
        from meshless_cloud.operators.local_metric import LocalAffine

        if not isinstance(affine, LocalAffine):
            raise TypeError("affine must be a LocalAffine or None")
        if query.shape == (3,) or (stencil.ndim == 2 and stencil.shape[1] == 3):
            raise ValueError("affine metric contexts are two-dimensional only")
        scalar_affine = (
            affine.B[0, 1] == 0.0 and affine.B[1, 0] == 0.0 and affine.B[0, 0] == affine.B[1, 1]
        )
        if scalar_affine:
            affine = None
        else:
            if query.shape != (2,) or stencil.ndim != 2 or stencil.shape[1] != 2:
                raise ValueError("center and points must have shapes (2,) and (k, 2)")
            transformed = (stencil - query) @ affine.B.T
            coefficient_map: dict[str, dict[str, float]] = {
                "identity": {"identity": 1.0},
                "dx": {"dx": affine.B[0, 0], "dy": affine.B[1, 0]},
                "dy": {"dx": affine.B[0, 1], "dy": affine.B[1, 1]},
                "dxx": {
                    "dxx": affine.B[0, 0] ** 2,
                    "dxy": 2.0 * affine.B[0, 0] * affine.B[1, 0],
                    "dyy": affine.B[1, 0] ** 2,
                },
                "dxy": {
                    "dxx": affine.B[0, 0] * affine.B[0, 1],
                    "dxy": affine.B[0, 0] * affine.B[1, 1] + affine.B[1, 0] * affine.B[0, 1],
                    "dyy": affine.B[1, 0] * affine.B[1, 1],
                },
                "dyy": {
                    "dxx": affine.B[0, 1] ** 2,
                    "dxy": 2.0 * affine.B[0, 1] * affine.B[1, 1],
                    "dyy": affine.B[1, 1] ** 2,
                },
            }
            coefficient_map["laplacian"] = {
                name: coefficient_map["dxx"].get(name, 0.0) + coefficient_map["dyy"].get(name, 0.0)
                for name in ("dxx", "dxy", "dyy")
            }
            primitives = tuple(
                dict.fromkeys(
                    primitive
                    for operator in requested
                    for primitive, coefficient in coefficient_map[operator].items()
                    if coefficient != 0.0
                )
            )
            local = compute_weights(
                np.zeros(2, dtype=np.float64),
                transformed,
                primitives,
                degree=degree,
                phs_order=phs_order,
            )
            result: dict[str, LocalWeights] = {}
            for operator in requested:
                terms = coefficient_map[operator]
                weights = sum(
                    coefficient * local[name].weights
                    for name, coefficient in terms.items()
                    if coefficient != 0.0
                )
                solution = sum(
                    coefficient * local[name].solution
                    for name, coefficient in terms.items()
                    if coefficient != 0.0
                )
                result[operator] = LocalWeights(
                    weights=np.asarray(weights, dtype=np.float64),
                    scale=local[primitives[0]].scale,
                    augmented_matrix=local[primitives[0]].augmented_matrix,
                    solution=np.asarray(solution, dtype=np.float64),
                    reproduction_residual=max(
                        local[name].reproduction_residual
                        for name, coefficient in terms.items()
                        if coefficient != 0.0
                    ),
                )
            return result
    if query.shape == (3,) and stencil.ndim == 2 and stencil.shape[1] == 3:
        from meshless_cloud.operators.rbffd3d import compute_weights_3d

        return compute_weights_3d(query, stencil, requested, degree=degree, phs_order=phs_order)
    unsupported = sorted(set(requested) - _SUPPORTED_OPERATORS)
    if unsupported:
        raise ValueError(f"unsupported operators: {unsupported}")
    if not isinstance(degree, int) or degree < 0:
        raise ValueError("degree must be a nonnegative integer")
    required_degree = max(_operator_order(operator) for operator in requested)
    if degree < required_degree:
        raise ValueError(f"degree must be at least {required_degree} for requested operators")
    if phs_order != 5:
        raise ValueError("phs_order must be 5 for the current two-dimensional kernel")

    if query.shape != (2,) or stencil.ndim != 2 or stencil.shape[1] != 2:
        raise ValueError("center and points must have shapes (2,) and (k, 2)")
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

    phi = cdist(normalized, normalized) ** phs_order
    augmented = np.block(
        [
            [phi, polynomial],
            [polynomial.T, np.zeros((basis_size, basis_size), dtype=np.float64)],
        ]
    )
    polynomial_rhs = {operator: _polynomial_rhs(degree, operator) for operator in requested}
    right_hand_sides = np.column_stack(
        [
            np.concatenate((_rbf_rhs(normalized, operator, phs_order), polynomial_rhs[operator]))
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
        order = _operator_order(operator)
        normalized_weights = solutions[: len(stencil), column]
        weights = normalized_weights / scale**order
        residual = float(
            np.max(np.abs(polynomial.T @ normalized_weights - polynomial_rhs[operator]))
        )
        results[operator] = LocalWeights(
            weights=np.asarray(weights, dtype=np.float64),
            scale=scale,
            augmented_matrix=augmented,
            solution=np.asarray(solutions[:, column], dtype=np.float64),
            reproduction_residual=residual,
        )
    return results


def weights_vjp(
    center: NDArray[np.float64],
    points: NDArray[np.float64],
    bar_weights: Mapping[str, NDArray[np.float64]],
    *,
    degree: int,
    phs_order: int = 5,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Reverse a scalar depending on one or more local physical weight vectors."""

    requested = tuple(bar_weights)
    if not requested:
        raise ValueError("bar_weights must be a nonempty operator mapping")
    query = np.asarray(center, dtype=np.float64)
    stencil = np.asarray(points, dtype=np.float64)
    if query.shape == (3,) and stencil.ndim == 2 and stencil.shape[1] == 3:
        raise NotImplementedError("three-dimensional weight VJP is not supported")
    forward = compute_weights(center, points, requested, degree=degree, phs_order=phs_order)
    point_count = len(stencil)
    scale = forward[requested[0]].scale
    normalized = (stencil - query) / scale
    augmented = forward[requested[0]].augmented_matrix
    bar_solutions = np.zeros((len(augmented), len(requested)), dtype=np.float64)
    upstream: dict[str, NDArray[np.float64]] = {}
    for column, operator in enumerate(requested):
        bar = np.asarray(bar_weights[operator], dtype=np.float64)
        if bar.shape != (point_count,):
            raise ValueError(f"bar_weights[{operator!r}] must have shape ({point_count},)")
        if not np.all(np.isfinite(bar)):
            raise ValueError("bar_weights must contain only finite values")
        upstream[operator] = bar
        bar_solutions[:point_count, column] = bar / scale ** _operator_order(operator)
    try:
        adjoints = solve(
            augmented.T,
            bar_solutions,
            assume_a="sym",
            check_finite=True,
        )
    except LinAlgError as exc:
        raise LocalStencilError("local augmented VJP system is singular") from exc

    normalized_gradient = np.zeros_like(normalized)
    direct_scale_gradient = 0.0
    polynomial_gradient = _polynomial_gradient(normalized, degree)
    differences = normalized[:, None, :] - normalized[None, :, :]
    pair_radius = np.linalg.norm(differences, axis=2)
    phi_gradient = 5.0 * pair_radius[:, :, None] ** 3 * differences
    for column, operator in enumerate(requested):
        solution = forward[operator].solution
        adjoint = adjoints[:, column]
        z_nodes, z_polynomial = solution[:point_count], solution[point_count:]
        mu_nodes, mu_polynomial = adjoint[:point_count], adjoint[point_count:]
        bar_phi = -np.outer(mu_nodes, z_nodes)
        normalized_gradient += np.sum((bar_phi + bar_phi.T)[:, :, None] * phi_gradient, axis=1)
        bar_polynomial = -np.outer(mu_nodes, z_polynomial) - np.outer(z_nodes, mu_polynomial)
        normalized_gradient += np.einsum("kl,kld->kd", bar_polynomial, polynomial_gradient)
        normalized_gradient += mu_nodes[:, None] * _rbf_rhs_gradient(normalized, operator)
        order = _operator_order(operator)
        direct_scale_gradient -= (
            order / scale * float(upstream[operator] @ forward[operator].weights)
        )

    scale_gradient = direct_scale_gradient - float(
        np.sum(normalized_gradient * normalized) / scale
    )
    offsets = stencil - query
    point_gradients = (
        normalized_gradient / scale + (scale_gradient / (point_count * scale)) * offsets
    )
    center_gradient = -np.sum(point_gradients, axis=0)
    if not np.all(np.isfinite(point_gradients)) or not np.all(np.isfinite(center_gradient)):
        raise FloatingPointError("local weight VJP produced a nonfinite coordinate gradient")
    return center_gradient, point_gradients
