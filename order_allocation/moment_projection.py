"""Fixed-support QR correction and corresponding low-rank state update.

The physical matrices must be CSR matrices with homogeneous Dirichlet data.
Cloud columns are stable ID, x, y and node kind (zero for interior).
"""

import time
from math import fsum

import numpy as np
from scipy.sparse.linalg import splu

GATE = 1e-10


def require(test, message):
    if not test:
        raise ValueError(message)


def polynomial_system(center, support, degree):
    offsets = support - center
    scale_sq = float(np.max(np.sum(offsets**2, axis=1)))
    x, y = (offsets / np.sqrt(scale_sq)).T
    powers = [(a, total - a) for total in range(degree + 1) for a in range(total + 1)]
    basis = np.column_stack([x**a * y**b for a, b in powers])
    target = np.array([-2.0 if exponent in ((2, 0), (0, 2)) else 0.0 for exponent in powers])
    return basis, target, scale_sq


def stable_defect(basis, target, weights):
    return target - np.array(
        [fsum(a * b for a, b in zip(column, weights, strict=True)) for column in basis.T]
    )


def project_physical(matrix, cloud, positions, high_ids):
    repaired = matrix.copy()
    ii = np.flatnonzero(cloud[:, 3] == 0)
    records = []
    for row in ii:
        start, end = matrix.indptr[row : row + 2]
        cols = matrix.indices[start:end]
        degree = 10 if int(cloud[row, 0]) in high_ids else 6
        basis, target, scale_sq = polynomial_system(positions[row], positions[cols], degree)
        weights = matrix.data[start:end] * scale_sq
        error = stable_defect(basis, target, weights)
        before = float(np.max(np.abs(error)))
        if before <= GATE:
            continue
        q, r = np.linalg.qr(basis, mode="reduced")
        delta = q @ np.linalg.solve(r.T, error)
        repaired.data[start:end] = (weights + delta) / scale_sq
        actual_weights = repaired.data[start:end] * scale_sq
        after = float(np.max(np.abs(stable_defect(basis, target, actual_weights))))
        require(after <= GATE, "Stored row still fails the original moment tolerance")
        records.append(
            {
                "row": int(row),
                "node_id": int(cloud[row, 0]),
                "degree": degree,
                "before": before,
                "after_stable_sum": after,
                "columns": cols.tolist(),
                "delta_max_abs_physical": float(
                    np.max(np.abs(repaired.data[start:end] - matrix.data[start:end]))
                ),
                "normal_equation_reproduction_defect": float(
                    np.max(np.abs(basis.T @ delta - error))
                ),
            }
        )
    require(
        np.array_equal(repaired.indptr, matrix.indptr)
        and np.array_equal(repaired.indices, matrix.indices),
        "Stencil graph changed",
    )
    return repaired, records


def corrected_state(matrix, repaired, old, force, interior, records):
    row_ids = [record["row"] for record in records]
    if not row_ids:
        return old.copy(), {"influence_rhs": 0, "update_condition": None}
    where = np.searchsorted(interior, row_ids)
    require(np.array_equal(interior[where], row_ids), "Unexpected repaired boundary row")
    start = time.perf_counter()
    factor = splu(matrix[interior][:, interior].tocsc())
    factor_wall = time.perf_counter() - start
    basis = np.zeros((len(interior), len(row_ids)))
    basis[where, np.arange(len(row_ids))] = 1.0
    start = time.perf_counter()
    influence = factor.solve(basis)
    delta = (repaired - matrix)[row_ids][:, interior]
    small = np.eye(len(row_ids)) + delta @ influence
    state = old.copy()
    state[interior] -= influence @ np.linalg.solve(small, delta @ old[interior])
    residual = float(np.max(np.abs(repaired @ state - force)))
    require(residual <= GATE, "Corrected solution violates the original raw residual tolerance")
    return state, {
        "influence_rhs": len(row_ids),
        "influence_factor_wall": factor_wall,
        "influence_and_update_wall": time.perf_counter() - start,
        "update_condition": float(np.linalg.cond(small)),
        "max_saved_state_delta": float(np.max(np.abs(state - old))),
    }
