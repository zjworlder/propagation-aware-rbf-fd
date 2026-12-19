"""Selection and geometric proposal primitives for the joint controller."""

import numpy as np

BRANCHES = ((0, 0), (12, 4), (8, 8), (4, 12))


def select_candidate(parent_losses, candidates):
    """Select (node count, losses, branch order, payload) or return None.

    Losses must have been recomputed on the full candidate after movement.
    """
    p = np.asarray(parent_losses, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or np.any(p <= 0):
        raise ValueError("parent losses must be positive and finite")
    accepted = []
    for n, losses, order, payload in candidates:
        j = np.asarray(losses, dtype=float)
        if j.shape != p.shape or not np.isfinite(j).all() or np.any(j < 0):
            raise ValueError("invalid candidate losses")
        if np.all(j <= p + 64 * np.finfo(float).eps * p) and np.sum(p - j) >= max(
            1e-6 * np.sum(p), 1e-24
        ):
            accepted.append(((n, float(np.max(j / p)), float(np.sum(j)), order), payload))
    return min(accepted, key=lambda x: x[0])[1] if accepted else None


def deletion_indices(ids, interior, adjoints, source, count):
    """Order interior nodes by the training adjoint-source proxy and stable ID."""
    ii = np.asarray(interior, dtype=int)
    scores = np.sum(np.abs(np.asarray(adjoints) * np.asarray(source)[ii]), axis=1)
    if not 0 <= count <= len(ii) or not np.isfinite(scores).all():
        raise ValueError("invalid deletion request")
    return ii[np.lexsort((np.asarray(ids)[ii], scores))[:count]]


def geometric_deletions(points, ids, interior, count):
    """Repeated nearest-neighbour coarsening, with stable IDs breaking ties."""
    points = np.asarray(points, dtype=float)
    ids = np.asarray(ids)
    eligible = set(np.asarray(interior, dtype=int).tolist())
    if count < 0 or count > len(eligible):
        raise ValueError("invalid count")
    active = list(range(len(points)))
    deleted = []
    for _ in range(count):
        xy = points[active]
        d = np.linalg.norm(xy[:, None] - xy[None, :], axis=2)
        np.fill_diagonal(d, np.inf)
        nearest = d.min(axis=1)
        i = min(
            (k for k in range(len(active)) if active[k] in eligible),
            key=lambda k: (nearest[k], ids[active[k]]),
        )
        deleted.append(active.pop(i))
    return np.asarray(deleted, dtype=int)


def annulus_scales(points, interior, inner_radius=0.3, outer_radius=1.0):
    """Parent nearest-neighbour scale and allowable displacement scale."""
    x = np.asarray(points, dtype=float)
    ii = np.asarray(interior, dtype=int)
    d = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    h = d.min(axis=1)
    r = np.linalg.norm(x, axis=1)
    rho = np.zeros(len(x))
    rho[ii] = np.minimum(h[ii], np.minimum(r[ii] - inner_radius, outer_radius - r[ii]) / 2)
    if not np.isfinite(h).all() or np.any(h <= 0) or np.any(rho[ii] <= 0):
        raise ValueError("invalid annulus spacing")
    return h, rho


def propose_topology(
    points,
    ids,
    interior,
    adjoints,
    source,
    queries,
    weights,
    errors,
    delete_count,
    birth_ids,
    scan_limit=256,
    inner_radius=0.3,
    outer_radius=1.0,
):
    """Original ranked deletion/insertion proposal; caller certifies final geometry.

    A failed insertion returns None. Birth IDs must be reserved before this call.
    """
    x = np.asarray(points, dtype=float)
    ids = np.asarray(ids)
    ii = np.asarray(interior, dtype=int)
    q = np.asarray(queries, dtype=float)
    w = np.asarray(weights)
    e = np.asarray(errors)
    births = np.asarray(birth_ids, dtype=ids.dtype)
    if len(np.unique(births)) != len(births) or np.intersect1d(ids, births).size:
        raise ValueError("birth IDs must be new and unique")
    death = deletion_indices(ids, ii, adjoints, source, delete_count)
    keep = np.ones(len(x), dtype=bool)
    keep[death] = False
    h, _ = annulus_scales(x, ii, inner_radius, outer_radius)
    energy = np.sum(w[:, None] * e**2, axis=1)
    if not np.isfinite(energy).all():
        raise ValueError("invalid query energy")
    rank = np.lexsort((np.arange(len(q)), -energy))
    chosen = []
    anchors = []
    for qi in rank[:scan_limit]:
        if len(chosen) >= len(births):
            break
        point = q[qi]
        dist = np.linalg.norm(x - point, axis=1)
        anchor = int(np.lexsort((ids, dist))[0])
        length = dist[anchor]
        if not np.isfinite(length) or length == 0:
            continue
        proposed = point + 0.05 * h[anchor] * (point - x[anchor]) / length
        radius = np.linalg.norm(proposed)
        if not inner_radius < radius < outer_radius:
            continue
        if np.any(np.linalg.norm(q - proposed, axis=1) == 0):
            continue
        if np.any(
            np.linalg.norm(x[keep] - proposed, axis=1) < 0.3 * np.minimum(h[keep], h[anchor])
        ):
            continue
        if any(
            np.linalg.norm(t - proposed) < 0.3 * min(ah, h[anchor])
            for t, ah in zip(chosen, anchors)
        ):
            continue
        chosen.append(proposed)
        anchors.append(h[anchor])
    if len(chosen) != len(births):
        return None
    return dict(
        points=np.vstack((x[keep], np.asarray(chosen).reshape(-1, 2))),
        ids=np.r_[ids[keep], births],
        deleted_ids=ids[death],
    )


from scipy.spatial.distance import cdist


def pair_spacing_legal(old_ids, old_xy, ids, xy, factor: float) -> bool:
    """Use pre-edit local NN scales; births inherit the nearest pre-edit scale.

    This prevents a remote dense pair or a new close pair from shrinking its own
    acceptance threshold. All pairs use factor * min(h_i, h_j).
    """
    distances = cdist(old_xy, old_xy)
    np.fill_diagonal(distances, np.inf)
    old_h = np.min(distances, axis=1)
    lookup = {int(node): i for i, node in enumerate(old_ids)}
    h = np.array(
        [
            old_h[lookup[int(node)]]
            if int(node) in lookup
            else old_h[np.argmin(np.linalg.norm(old_xy - p, axis=1))]
            for node, p in zip(ids, xy)
        ]
    )
    d = cdist(xy, xy)
    np.fill_diagonal(d, np.inf)
    return bool(np.all(d >= factor * np.minimum(h[:, None], h[None, :])) and np.min(d) > 0.0)
