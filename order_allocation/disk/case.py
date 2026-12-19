"""Deterministic filled-disk inputs and manufactured Poisson fields.

Source values are the interior forcing, including at boundary coordinates;
callers are responsible for imposing the zero Dirichlet boundary data.
"""

from hashlib import sha256

import numpy as np

from meshless_cloud.cloud.model import CloudMetadata, NodeCloud, NodeKind

from .query import QuerySet

NODES = 1504
BOUNDARY_COUNT = 145
GENERATOR_ID = "disk-polar-rings-largest-remainder-v1"


def _xy(xy):
    x = np.asarray(xy, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] not in (2, 3) or not np.isfinite(x).all():
        raise ValueError("coordinates must be a finite (N, 2|3) array")
    return x[:, :2]


def disk_distance_to_boundary(xy):
    return 1.0 - np.linalg.norm(_xy(xy), axis=1)


def disk_contains(point):
    p = np.asarray(point, dtype=np.float64)
    return bool(p.shape == (2,) and np.isfinite(p).all() and np.linalg.norm(p) < 1.0)


def _cloud(ids, xy, boundary, seed, digest):
    xy = _xy(xy)
    ids = np.asarray(ids, dtype=np.int64)
    boundary = np.asarray(boundary, dtype=bool)
    n = len(xy)
    if ids.shape != (n,) or boundary.shape != (n,) or n == 0 or len(np.unique(ids)) != n:
        raise ValueError("invalid cloud IDs or boundary mask")
    r = np.linalg.norm(xy, axis=1)
    if np.any(np.abs(r[boundary] - 1.0) > 2e-12) or np.any(r[~boundary] >= 1.0):
        raise ValueError("invalid disk geometry")
    kind = np.full(n, NodeKind.INTERIOR, dtype=np.int8)
    kind[boundary] = NodeKind.FARFIELD
    tags = np.full(n, -1, dtype=np.int32)
    tags[boundary] = 2
    normals = np.zeros((n, 3), dtype=np.float64)
    normals[boundary, :2] = xy[boundary] / r[boundary, None]
    return NodeCloud(
        xyz=np.column_stack((xy, np.zeros(n))),
        kind=kind,
        boundary_tag=tags,
        normal_domain=normals,
        normal_body=-normals,
        h=np.full(n, np.sqrt(np.pi / n)),
        metric=np.repeat(np.eye(3)[None], n, axis=0),
        layer=np.zeros(n, dtype=np.int16),
        parent=np.full(n, -1, dtype=np.int64),
        weight=np.full(n, np.pi / n),
        sdf=1.0 - r,
        ids=ids,
        metadata=CloudMetadata("2.0", "disk", GENERATOR_ID, int(seed), 2, digest, "unavailable"),
    )


def disk_cloud(seed):
    """Return 145 fixed boundary and 1359 seeded interior nodes."""
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, (bool, np.bool_)):
        raise ValueError("seed must be an integer")
    h = np.sqrt(np.pi / NODES)
    rings = int(round(1.0 / h)) - 1
    radii = np.arange(1, rings + 1) / (rings + 1)
    total = NODES - BOUNDARY_COUNT - 1  # include the origin explicitly
    raw = total * radii / radii.sum()
    counts = np.floor(raw).astype(int)
    order = np.lexsort((np.arange(rings), -(raw - counts)))
    counts[order[: total - counts.sum()]] += 1
    rng = np.random.default_rng(int(seed))
    parts = [np.zeros((1, 2))]
    for j, (r, n) in enumerate(zip(radii, counts)):
        rr = r + rng.uniform(-0.1 * h, 0.1 * h, n)
        theta = (
            2 * np.pi * np.arange(n) / n
            + (j % 2) * np.pi / n
            + rng.uniform(-0.1 * h, 0.1 * h, n) / r
        )
        parts.append(rr[:, None] * np.column_stack((np.cos(theta), np.sin(theta))))
    theta = 2 * np.pi * np.arange(BOUNDARY_COUNT) / BOUNDARY_COUNT
    boundary_xy = np.column_stack((np.cos(theta), np.sin(theta)))
    xy = np.vstack((boundary_xy, *parts))
    ids = np.arange(4_000_000, 4_000_000 + NODES, dtype=np.int64)
    b = np.arange(NODES) < BOUNDARY_COUNT
    digest = sha256((GENERATOR_ID + ":" + str(seed)).encode()).hexdigest()
    return _cloud(ids, xy, b, seed, digest)


def rebuild_cloud(parent, ids, xy, label):
    """Rebuild while protecting every boundary ID, coordinate and array field."""
    ids = np.asarray(ids, dtype=np.int64)
    xy = _xy(xy)
    if ids.shape != (len(xy),) or len(np.unique(ids)) != len(ids):
        raise ValueError("invalid or repeated IDs")
    old = {int(v): i for i, v in enumerate(parent.ids) if parent.kind[i] != 0}
    new = {int(v): i for i, v in enumerate(ids)}
    if not old.keys() <= new.keys():
        raise ValueError("protected boundary ID missing")
    for ident, i in old.items():
        if not np.array_equal(xy[new[ident]], parent.xyz[i, :2]):
            raise ValueError("protected boundary coordinate changed")
    if np.array_equal(ids, parent.ids) and np.array_equal(xy, parent.xyz[:, :2]):
        return parent
    boundary = np.array([int(v) in old for v in ids], dtype=bool)
    digest = sha256(
        b"disk-rebuild-v1\0"
        + parent.logical_sha256.encode()
        + str(label).encode()
        + np.ascontiguousarray(ids, dtype="<i8").tobytes()
        + np.ascontiguousarray(xy, dtype="<f8").tobytes()
    ).hexdigest()
    draft = _cloud(ids, xy, boundary, parent.metadata.seed, digest)
    arrays = {k: np.array(getattr(draft, k), copy=True) for k in draft._ARRAY_FIELDS}
    for ident, i in old.items():
        for k in arrays:
            arrays[k][new[ident]] = getattr(parent, k)[i]
    return NodeCloud(**arrays, metadata=draft.metadata)


def disk_query_set(name, role, order):
    """Tensor Gauss--Legendre quadrature in radius and angle, with Jacobian r."""
    if not isinstance(order, int) or isinstance(order, bool) or order < 1:
        raise ValueError("order must be a positive integer")
    roots, weights = np.polynomial.legendre.leggauss(order)
    r, t = np.meshgrid((roots + 1) / 2, np.pi * (roots + 1), indexing="ij")
    wr, wt = np.meshgrid(weights / 2, np.pi * weights, indexing="ij")
    xy = np.column_stack(((r * np.cos(t)).ravel(), (r * np.sin(t)).ravel()))
    return QuerySet(name, role, xy, (wr * wt * r).ravel())


def _mode(xy, m, imaginary=False):
    x = _xy(xy)
    z = x[:, 0] + 1j * x[:, 1]
    power = z**m
    h = power.imag if imaginary else power.real
    r2 = np.sum(x * x, axis=1)
    return (1 - r2**3) * h, 12.0 * (m + 3) * r2**2 * h


def training_family(xy):
    pairs = [_mode(xy, m, imag) for m in (2, 3, 4, 5) for imag in (False, True)]
    return np.column_stack([p[0] for p in pairs]), np.column_stack([p[1] for p in pairs])


def source_gradient(xy):
    x = _xy(xy)
    z = x[:, 0] + 1j * x[:, 1]
    r2 = np.sum(x * x, axis=1)
    result = []
    for m in (2, 3, 4, 5):
        h = z**m
        d = m * z ** (m - 1)
        for imag in (False, True):
            hv = h.imag if imag else h.real
            dx = d.imag if imag else d.real
            dy = d.real if imag else -d.imag
            result.append(
                12.0
                * (m + 3)
                * (
                    4 * r2[:, None] * x * hv[:, None]
                    + r2[:, None] ** 2 * np.column_stack((dx, dy))
                )
            )
    return np.stack(result, axis=1)


def physical_family(xy):
    u6, f6 = _mode(xy, 6)
    u7, f7 = _mode(xy, 7)
    return (
        np.column_stack((u6, u7, u6 + u7, u6 - u7)),
        np.column_stack((f6, f7, f6 + f7, f6 - f7)),
    )
