"""Fixed-support PHS5 Poisson assembly and eight-field training losses."""

import numpy as np
from scipy.sparse import csr_matrix

from meshless_cloud.operators.rbffd_nd import compute_weights

from ..metrics import checked_solve


def training_family(x):
    x = np.asarray(x, dtype=float)[:, :2]
    r = np.linalg.norm(x, axis=1)
    if np.any(r <= 0):
        raise ValueError("training source is singular at the origin")
    theta = np.arctan2(x[:, 1], x[:, 0])
    a = (r - 0.3) * (1 - r)
    u, f = [], []
    for m in (2, 3, 4, 5):
        for trig in (np.cos, np.sin):
            z = trig(m * theta)
            u.append(a * z)
            f.append((4 - 1.3 / r + m * m * a / r**2) * z)
    return np.column_stack(u), np.column_stack(f)


def assemble_fixed(points, interior, physical_supports, queries, query_supports, degree=6):
    """Build A and P on supplied fixed memberships; caller checks visibility/geometry."""
    x = np.asarray(points, dtype=float)[:, :2]
    q = np.asarray(queries, dtype=float)[:, :2]
    ii = np.asarray(interior, dtype=int)
    ps = np.asarray(physical_supports, dtype=int)
    qs = np.asarray(query_supports, dtype=int)
    n = len(x)
    if (
        ps.ndim != 2
        or qs.ndim != 2
        or len(ps) != len(ii)
        or len(qs) != len(q)
        or len(np.unique(ii)) != len(ii)
        or np.any(ii < 0)
        or np.any(ii >= n)
        or np.any(ps < 0)
        or np.any(ps >= n)
        or np.any(qs < 0)
        or np.any(qs >= n)
    ):
        raise ValueError("invalid support indices")
    boundary = np.setdiff1d(np.arange(n), ii)
    rows = boundary.tolist()
    cols = boundary.tolist()
    vals = np.ones(len(boundary)).tolist()
    for i, idx in zip(ii, ps):
        w = compute_weights(x[i], x[idx], ("dxx", "dyy"), degree=degree)
        rows.extend([int(i)] * len(idx))
        cols.extend(idx.tolist())
        vals.extend((-(w["dxx"].weights + w["dyy"].weights)).tolist())
    a = csr_matrix((vals, (rows, cols)), shape=(n, n))
    rows = []
    cols = []
    vals = []
    for j, idx in enumerate(qs):
        w = compute_weights(q[j], x[idx], ("identity",), degree=degree)["identity"].weights
        rows.extend([j] * len(idx))
        cols.extend(idx.tolist())
        vals.extend(w.tolist())
    return a, csr_matrix((vals, (rows, cols)), shape=(len(q), n))


def solve_training(points, queries, weights, interior, A, P, boundary_values=None):
    """Solve state and true transpose adjoints on an already assembled cloud."""
    x = np.asarray(points)
    q = np.asarray(queries)
    w = np.asarray(weights, dtype=float)
    ii = np.asarray(interior, dtype=int)
    bb = np.setdiff1d(np.arange(len(x)), ii)
    if w.shape != (len(q),) or np.any(w < 0) or not np.isfinite(w).all():
        raise ValueError("invalid query weights")
    truth, _ = training_family(q)
    _, f = training_family(x)
    bv = (
        np.zeros((len(bb), 8))
        if boundary_values is None
        else np.asarray(boundary_values, dtype=float)
    )
    if bv.shape != (len(bb), 8):
        raise ValueError("boundary shape")
    f[bb] = bv
    U, forward_checks = checked_solve(A, f, ii)
    E = np.asarray(P @ U) - truth
    losses = np.sum(w[:, None] * E**2, axis=0)
    rhs = 2 * np.asarray(P[:, ii].T @ (w[:, None] * E))
    adjoints, adjoint_checks = checked_solve(A, rhs, ii, transpose=True)
    state_residual = np.asarray(A[ii, :] @ U - f[ii])
    adjoint_residual = np.asarray(A[ii, :][:, ii].T @ adjoints - rhs)
    return dict(
        forward_checks=forward_checks,
        adjoint_checks=adjoint_checks,
        U=U,
        F=f,
        E=E,
        T=truth,
        Jcols=losses,
        Lambda=adjoints,
        interior=ii,
        boundary=bb,
        state_residual=state_residual,
        adjoint_residual=adjoint_residual,
    )


def directional_check(points, direction, gradients, step, evaluate):
    """Central loss difference; evaluate must rebuild on identical fixed supports.

    Query positions, targets, boundary coordinates and support membership must be
    held fixed by the caller. This function cannot independently certify that.
    """
    x = np.asarray(points, dtype=float)
    d = np.asarray(direction, dtype=float)
    g = np.asarray(gradients, dtype=float)
    if d.shape != x.shape or g.shape[1:] != x.shape or not np.isfinite(step) or step <= 0:
        raise ValueError("invalid direction or step")
    plus = np.asarray(evaluate(x + step * d))
    minus = np.asarray(evaluate(x - step * d))
    base = np.asarray(evaluate(x))
    fd = (plus - minus) / (2 * step)
    analytic = np.einsum("lnd,nd->l", g, d)
    scale = np.maximum.reduce((np.abs(fd), np.abs(analytic), np.abs(base)))
    discrepancy = np.divide(np.abs(fd - analytic), scale, out=np.zeros_like(fd), where=scale > 0)
    return dict(finite_difference=fd, analytic=analytic, scaled_discrepancy=discrepancy)
