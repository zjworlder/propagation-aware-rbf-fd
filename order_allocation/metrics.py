"""Field norms, accuracy gates and finite-dimensional comparison statistics."""

import numpy as np
from scipy.linalg import eigh

TOLERANCE = 1.0e-3
TRIGGER = 5.0e-5


def gram(errors, weights):
    """One signed field per column. Weights include the polar Jacobian."""
    e, w = np.asarray(errors, float), np.asarray(weights, float)
    if (
        e.ndim != 2
        or min(e.shape) == 0
        or w.shape != (len(e),)
        or not np.isfinite(e).all()
        or not np.isfinite(w).all()
        or np.any(w <= 0)
    ):
        raise ValueError("Expected finite signed fields and positive point weights")
    z = np.sqrt(w[:, None]) * e
    g = z.T @ z
    return (g + g.T) * 0.5


def field_norms(errors, weights):
    return np.sqrt(np.diag(gram(errors, weights)))


def quadrature_gate(e43, e57, e79=None):
    """Absolute error test only. Algebraic and boundary checks remain separate.

    Returns (passed, needs_q79) per load. Missing required Q79 means no pass.
    Untriggered Q79 entries may be NaN and never override failed coarse rules.
    """
    a, b = np.asarray(e43, float), np.asarray(e57, float)
    if a.shape != b.shape or not a.size:
        raise ValueError("Q43/Q57 shape mismatch or empty input")
    needs = np.abs(a - b) > TRIGGER
    ok = (a >= 0) & (b >= 0) & (a <= TOLERANCE) & (b <= TOLERANCE)
    if e79 is None:
        return ok & ~needs, needs
    c = np.asarray(e79, float)
    if c.shape != b.shape:
        raise ValueError("Supply one Q79 slot per load")
    good = (c >= 0) & (c <= TOLERANCE) & (np.abs(c - b) <= TRIGGER)
    return ok & (~needs | good), needs


def worst_combination(candidate, reference, weights):
    """Extremize the ratio of squared norms at identical coefficients."""
    a, b = gram(candidate, weights), gram(reference, weights)
    if a.shape != b.shape:
        raise ValueError("The load bases must match")
    spectrum = np.linalg.eigvalsh(b)
    if spectrum[0] <= 0 or spectrum[-1] / spectrum[0] > 1.0e12:
        raise ValueError("The reference error Gram is singular or ill-conditioned")
    eig, vectors = eigh(a, b)
    v = vectors[:, -1] / np.linalg.norm(vectors[:, -1])
    return dict(
        squared_ratio=float(eig[-1]),
        coefficients=v,
        candidate_error=float(np.sqrt(max(0.0, v @ a @ v))),
        reference_error=float(np.sqrt(v @ b @ v)),
        unit_ball_error=float(np.sqrt(np.linalg.eigvalsh(a)[-1])),
    )


def combination_bounds(errors43, w43, errors57, w57):
    """Bounds on absolute errors and their gap on the unit coefficient ball."""

    def root(g):
        eigenvalues, v = np.linalg.eigh(g)
        return (v * np.sqrt(np.maximum(eigenvalues, 0.0))) @ v.T

    u, v = root(gram(errors43, w43)), root(gram(errors57, w57))
    if u.shape != v.shape:
        raise ValueError("The load bases must match")
    return tuple(float(np.linalg.norm(m, 2)) for m in (u, v, u - v))


def sensitivity(candidate, reference):
    """Reductions as fractions, with one omission for each paired load."""
    a, b = np.asarray(candidate, float), np.asarray(reference, float)
    if (
        a.ndim != 1
        or a.size < 2
        or a.shape != b.shape
        or np.any(a < 0)
        or np.any(b <= 0)
        or not np.isfinite([a, b]).all()
    ):
        raise ValueError("Expected paired errors with positive reference errors")
    leave_one_out = np.array(
        [1 - np.delete(a, i).sum() / np.delete(b, i).sum() for i in range(len(a))]
    )
    return dict(
        reduction=1 - a.mean() / b.mean(),
        equal_weight=1 - (a / b).mean(),
        wins=int((a < b).sum()),
        leave_one_out=leave_one_out,
    )


def checked_solve(matrix, rhs, interior, transpose=False):
    """One sparse factorization, per-column diagnostics and at most one correction.

    The boundary rows are identity. A transposed solve accepts interior data only.
    """
    from scipy.sparse.linalg import splu

    ii = np.asarray(interior, dtype=int)
    bb = np.setdiff1d(np.arange(matrix.shape[0]), ii)
    a = matrix[ii][:, ii].tocsc()
    fac = splu(a)
    m = a.T if transpose else matrix
    size = np.max(np.asarray(abs(m).sum(axis=1)))

    def diagnostics(x, f):
        raw = np.max(np.abs(m @ x - f))
        scale = size * np.max(np.abs(x)) + np.max(np.abs(f))
        return float(raw), float(raw / scale if scale else raw)

    out = np.empty_like(rhs, dtype=float)
    records = []
    for k in range(rhs.shape[1]):
        f = rhs[:, k]
        if transpose:
            x = fac.solve(f, trans="T")
        else:
            x = np.array(f, dtype=float, copy=True)
            x[ii] = fac.solve(f[ii] - matrix[ii][:, bb] @ f[bb])
        raw, backward = diagnostics(x, f)
        if not np.isfinite([raw, backward]).all() or backward > 1.0e-10:
            raise ArithmeticError("Initial backward error")
        if raw > 1.0e-10:
            residual = f - m @ x
            if transpose:
                x += fac.solve(residual, trans="T")
            else:
                x[ii] += fac.solve(residual[ii])
        final, eta = diagnostics(x, f)
        if not np.isfinite([final, eta]).all() or max(final, eta) > 1.0e-10:
            raise ArithmeticError("Final residual or backward error")
        if not transpose and not np.array_equal(x[bb], f[bb]):
            raise ArithmeticError("Dirichlet data changed")
        out[:, k] = x
        records.append(
            dict(
                initial_raw=raw,
                initial_backward=backward,
                refined=raw > 1.0e-10,
                raw=final,
                backward=eta,
            )
        )
    return out, records
