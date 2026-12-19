"""Portable scientific kernels from the annulus local-order studies.

Support arrays must already be selected using the annular visibility predicate.
"""

import numpy as np
import scipy.sparse as sp
from scipy.linalg import solve

from meshless_cloud.operators.gfdm import compute_gfdm_weights_many
from meshless_cloud.operators.rbffd import polynomial_matrix
from meshless_cloud.operators.rbffd_nd import compute_weights


def visibility(starts, ends, inner=0.3, outer=1.0, tolerance=1e-12):
    start = np.asarray(starts, float)[..., :2]
    end = np.asarray(ends, float)[..., :2]
    if (
        start.ndim != 2
        or end.shape != start.shape
        or not np.isfinite(start).all()
        or not np.isfinite(end).all()
    ):
        raise ValueError("endpoints must be matching finite arrays")
    sr, er = np.linalg.norm(start, axis=1), np.linalg.norm(end, axis=1)
    inside = (
        (sr >= inner - tolerance)
        & (sr <= outer + tolerance)
        & (er >= inner - tolerance)
        & (er <= outer + tolerance)
    )
    v = end - start
    den = np.einsum("ij,ij->i", v, v)
    t = np.zeros(len(start))
    nz = den > 0
    t[nz] = np.clip(-np.einsum("ij,ij->i", start[nz], v[nz]) / den[nz], 0, 1)
    return inside & (np.linalg.norm(start + t[:, None] * v, axis=1) >= inner - tolerance)


def quadrature(order, inner=0.3, outer=1.0):
    if not isinstance(order, int) or isinstance(order, bool) or order < 1:
        raise ValueError("positive integer order required")
    x, w = np.polynomial.legendre.leggauss(order)
    r = inner + (outer - inner) * (x + 1) / 2
    theta = np.pi * (x + 1)
    rr, tt = np.meshgrid(r, theta, indexing="ij")
    wr, wt = np.meshgrid(w * (outer - inner) / 2, np.pi * w, indexing="ij")
    return np.column_stack(((rr * np.cos(tt)).ravel(), (rr * np.sin(tt)).ravel())), (
        rr * wr * wt
    ).ravel()


def radial_masks(xyz, interior, query):
    return np.asarray(interior, bool) & (
        np.sum(np.asarray(xyz)[:, :2] ** 2, axis=1) >= 0.545
    ), np.sum(np.asarray(query)[:, :2] ** 2, axis=1) >= 0.7725


def training_fields(xyz):
    xy = np.asarray(xyz)
    r = np.linalg.norm(xy[:, :2], axis=1)
    theta = np.arctan2(xy[:, 1], xy[:, 0])
    a = (r - 0.3) * (1 - r)
    if np.any(r == 0):
        raise ValueError("annular points must exclude origin")
    modes = [(m, f) for m in range(2, 6) for f in (np.cos, np.sin)]
    return (
        np.column_stack([a * f(m * theta) for m, f in modes]),
        np.column_stack([(4 - 1.3 / r + m * m * a / r**2) * f(m * theta) for m, f in modes]),
    )


def assemble_physical(xyz, groups, boundary, tolerance=1e-10):
    """groups: iterable of (degree, row indices, support index rows)."""
    xyz = np.asarray(xyz)
    n = len(xyz)
    rows = list(boundary)
    cols = list(boundary)
    values = [1.0] * len(rows)
    for degree, centers, supports in groups:
        if len(centers) != len(supports):
            raise ValueError("support count")
        for row, ix in zip(centers, supports):
            w = compute_weights(xyz[row, :2], xyz[ix, :2], ("dxx", "dyy"), degree=degree)
            if any(
                not np.isfinite(x.reproduction_residual) or x.reproduction_residual > tolerance
                for x in w.values()
            ):
                raise ValueError("reproduction failure")
            rows.extend([int(row)] * len(ix))
            cols.extend(ix)
            values.extend(-(w["dxx"].weights + w["dyy"].weights))
    return sp.csr_matrix((values, (rows, cols)), shape=(n, n))


def assemble_projection(xyz, query, groups, tolerance=1e-10):
    """groups: iterable of (degree, query row indices, support index rows)."""
    xyz = np.asarray(xyz)
    query = np.asarray(query)
    rows = []
    cols = []
    values = []
    for degree, centers, supports in groups:
        if len(centers) != len(supports):
            raise ValueError("support count")
        for row, ix in zip(centers, supports):
            w = compute_weights(query[row, :2], xyz[ix, :2], ("identity",), degree=degree)[
                "identity"
            ]
            if not np.isfinite(w.reproduction_residual) or w.reproduction_residual > tolerance:
                raise ValueError("reproduction failure")
            rows.extend([int(row)] * len(ix))
            cols.extend(ix)
            values.extend(w.weights)
    return sp.csr_matrix((values, (rows, cols)), shape=(len(query), len(xyz)))


def local_select(defect, ids, count):
    d = np.asarray(defect)
    ids = np.asarray(ids)
    order = np.argsort(ids, kind="stable")
    scores = np.linalg.norm(d, axis=1)
    if not 0 <= count <= len(ids) or not np.isfinite(scores).all():
        raise ValueError("invalid selection")
    return order[np.argsort(-scores[order], kind="stable")[:count]]


def propagation_select(z, defect, ids, count):
    z = np.asarray(z)
    d = np.asarray(defect)
    ids = np.asarray(ids)
    if z.shape[1] != len(ids) or d.shape[0] != len(ids) or not 0 <= count <= len(ids):
        raise ValueError("incompatible selection dimensions")
    residual = z @ d
    available = np.ones(len(ids), bool)
    z2 = np.sum(z * z, axis=0)
    d2 = np.sum(d * d, axis=1)
    order = np.argsort(ids, kind="stable")
    selected = []
    gains = []
    for _ in range(count):
        gain = 2 * np.einsum("pi,pl,il->i", z, residual, d, optimize=True) - z2 * d2
        winner = int(order[np.argmax(np.where(available[order], gain[order], -np.inf))])
        if not np.isfinite(gain[winner]):
            raise ValueError("nonfinite gain")
        selected.append(winner)
        gains.append(gain[winner])
        available[winner] = False
        residual -= np.outer(z[:, winner], d[winner])
    return np.asarray(selected, dtype=int), np.asarray(gains), residual


def gfdm_physical(xyz, interior, boundary, supports, degree=6, tolerance=1e-10):
    xyz = np.asarray(xyz)
    n = len(xyz)
    rows = list(boundary)
    cols = list(boundary)
    data = [1.0] * len(rows)
    errors = []
    for row, ix in zip(interior, supports):
        w = compute_gfdm_weights_many(
            xyz[row, :2], xyz[ix, :2], ("dxx", "dyy"), polynomial_degree=degree
        )
        d = xyz[ix, :2] - xyz[row, :2]
        scale = np.max(np.linalg.norm(d, axis=1))
        p = polynomial_matrix(d / scale, degree)
        if np.linalg.matrix_rank(p) < p.shape[1]:
            raise ValueError("rank failure")
        target = np.zeros(p.shape[1])
        target[3] = target[5] = -2
        value = -(w["dxx"].weights + w["dyy"].weights)
        err = max(
            w["dxx"].reproduction_residual,
            w["dyy"].reproduction_residual,
            np.max(np.abs(p.T @ value * scale**2 - target)),
        )
        if not np.isfinite(err) or err > tolerance:
            raise ValueError("reproduction failure")
        errors.append(err)
        rows.extend([int(row)] * len(ix))
        cols.extend(ix)
        data.extend(value)
    return sp.csr_matrix((data, (rows, cols)), shape=(n, n)), np.asarray(errors)


def gfdm_projection(xyz, query, supports, degree=6, tolerance=1e-10):
    xyz = np.asarray(xyz)
    query = np.asarray(query)
    rows = []
    cols = []
    data = []
    errors = []
    for j, (point, ix) in enumerate(zip(query, supports)):
        d = xyz[ix, :2] - point[:2]
        scale = np.max(np.linalg.norm(d, axis=1))
        p = polynomial_matrix(d / scale, degree)
        diag = np.exp(-((np.linalg.norm(d / scale, axis=1) / 0.75) ** 2))
        rhs = np.zeros(p.shape[1])
        rhs[0] = 1
        if np.linalg.matrix_rank(p) < p.shape[1]:
            raise ValueError("rank failure")
        w = diag * (p @ solve(p.T @ (diag[:, None] * p), rhs, assume_a="sym"))
        err = np.max(np.abs(p.T @ w - rhs))
        if not np.isfinite(err) or err > tolerance:
            raise ValueError("reproduction failure")
        errors.append(err)
        rows.extend([j] * len(ix))
        cols.extend(ix)
        data.extend(w)
    return sp.csr_matrix((data, (rows, cols)), shape=(len(query), len(xyz))), np.asarray(errors)
