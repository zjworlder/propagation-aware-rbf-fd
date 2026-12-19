"""Deterministic polar-ring generator with largest-remainder allocation."""

import json
from hashlib import sha256

import numpy as np

from meshless_cloud.cloud.model import CloudMetadata, NodeCloud, NodeKind

INNER_RADIUS = 0.3
OUTER_RADIUS = 1.0
GENERATOR_ID = "annulus-polar-rings-largest-remainder-v1"


def _largest_remainder(total: int, weights: np.ndarray) -> np.ndarray:
    raw = total * weights / np.sum(weights)
    counts = np.floor(raw).astype(np.int64)
    order = np.lexsort((np.arange(len(weights)), -(raw - counts)))
    counts[order[: total - int(np.sum(counts))]] += 1
    return counts


def annulus_cloud(*, nodes: int, seed: int) -> NodeCloud:
    """Build an exact-size deterministic polar-ring cloud.

    Fixtures require at least three interior rings; formal sizes naturally exceed
    that floor and retain the exact plan boundary-count formula.
    """

    if not isinstance(nodes, int) or isinstance(nodes, bool) or nodes < 96:
        raise ValueError("annulus nodes must be an integer of at least 96")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("annulus seed must be an integer")
    area = np.pi * (OUTER_RADIUS**2 - INNER_RADIUS**2)
    h0 = float(np.sqrt(area / nodes))
    inner_count = int(np.ceil(2.0 * np.pi * INNER_RADIUS / h0))
    outer_count = int(np.ceil(2.0 * np.pi * OUTER_RADIUS / h0))
    interior_count = nodes - inner_count - outer_count
    ring_count = max(3, int(round((OUTER_RADIUS - INNER_RADIUS) / h0)) - 1)
    if interior_count < ring_count:
        raise ValueError("annulus node count leaves too few points for the minimum rings")
    radii = INNER_RADIUS + (np.arange(1, ring_count + 1) / (ring_count + 1)) * (
        OUTER_RADIUS - INNER_RADIUS
    )
    ring_counts = _largest_remainder(interior_count, radii)
    if np.any(ring_counts < 3):
        raise ValueError("annulus ring allocation requires at least three points per ring")

    def circle(radius: float, count: int, offset: float = 0.0) -> np.ndarray:
        angles = 2.0 * np.pi * np.arange(count) / count + offset
        return radius * np.column_stack((np.cos(angles), np.sin(angles)))

    inner = circle(INNER_RADIUS, inner_count)
    outer = circle(OUTER_RADIUS, outer_count)
    rng = np.random.default_rng(seed)
    interior_parts: list[np.ndarray] = []
    for ring, (radius, count) in enumerate(zip(radii, ring_counts, strict=True)):
        base_offset = (ring % 2) * np.pi / int(count)
        radial_jitter = rng.uniform(-0.10 * h0, 0.10 * h0, int(count))
        tangential_jitter = rng.uniform(-0.10 * h0, 0.10 * h0, int(count)) / radius
        angles = 2.0 * np.pi * np.arange(int(count)) / int(count) + base_offset + tangential_jitter
        rr = radius + radial_jitter
        interior_parts.append(rr[:, None] * np.column_stack((np.cos(angles), np.sin(angles))))
    interior = np.vstack(interior_parts)
    xy = np.vstack((inner, outer, interior))
    xyz = np.column_stack((xy, np.zeros(nodes)))
    kind = np.full(nodes, NodeKind.INTERIOR, dtype=np.int8)
    kind[:inner_count] = NodeKind.WALL
    kind[inner_count : inner_count + outer_count] = NodeKind.FARFIELD
    boundary_tag = np.full(nodes, -1, dtype=np.int32)
    boundary_tag[:inner_count] = 1
    boundary_tag[inner_count : inner_count + outer_count] = 2
    normal_domain = np.zeros((nodes, 3), dtype=np.float64)
    normal_domain[:inner_count, :2] = -inner / INNER_RADIUS
    normal_domain[inner_count : inner_count + outer_count, :2] = outer / OUTER_RADIUS
    radius = np.linalg.norm(xy, axis=1)
    config = {
        "generator": GENERATOR_ID,
        "nodes": nodes,
        "seed": seed,
        "inner_radius": INNER_RADIUS,
        "outer_radius": OUTER_RADIUS,
        "h0": h0,
        "inner_count": inner_count,
        "outer_count": outer_count,
        "ring_count": ring_count,
        "ring_counts": ring_counts.tolist(),
        "jitter_bound_h0": 0.15,
    }
    config_sha = sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return NodeCloud(
        xyz=xyz.astype(np.float64),
        kind=kind,
        boundary_tag=boundary_tag,
        normal_domain=normal_domain,
        normal_body=-normal_domain,
        h=np.full(nodes, h0, dtype=np.float64),
        metric=np.repeat(np.eye(3)[None], nodes, axis=0),
        layer=np.zeros(nodes, dtype=np.int16),
        parent=np.full(nodes, -1, dtype=np.int64),
        weight=np.full(nodes, area / nodes, dtype=np.float64),
        sdf=np.minimum(radius - INNER_RADIUS, OUTER_RADIUS - radius),
        ids=np.arange(3_000_000, 3_000_000 + nodes, dtype=np.int64),
        metadata=CloudMetadata("2.0", "E3", GENERATOR_ID, seed, 2, config_sha, "unavailable"),
    )


from typing import Literal

from meshless_cloud.operators.neighbors import (
    PHYSICAL_DISTANCE_POLICY,
    build_neighbor_graph,
    prepare_stable_neighbor_index,
    select_stable_neighbor_row,
)

from ..disk.query import QueryGraph, QuerySet

VISIBILITY_TOLERANCE = 1.0e-12
VISIBILITY_RULE_ID = "annulus-origin-hole-segment-v1-tol1e-12"


def annulus_query_set(name: str, role: Literal["opt", "mon", "test"], order: int) -> QuerySet:
    """Return the fixed polar tensor Gauss--Legendre rule with Jacobian ``r``."""

    if not isinstance(order, int) or isinstance(order, bool) or order < 1:
        raise ValueError("order must be a positive integer")
    roots, weights = np.polynomial.legendre.leggauss(order)
    radii = 0.5 * (roots + 1.0) * (OUTER_RADIUS - INNER_RADIUS) + INNER_RADIUS
    wr = 0.5 * weights * (OUTER_RADIUS - INNER_RADIUS)
    theta = np.pi * (roots + 1.0)
    wt = np.pi * weights
    rr, tt = np.meshgrid(radii, theta, indexing="ij")
    wrr, wtt = np.meshgrid(wr, wt, indexing="ij")
    xy = np.column_stack(((rr * np.cos(tt)).ravel(), (rr * np.sin(tt)).ravel()))
    return QuerySet(name, role, xy, (wrr * wtt * rr).ravel())


def annulus_visibility(starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Return exact segment visibility with respect to the centered circular hole."""

    start = np.asarray(starts, dtype=np.float64)[..., :2]
    end = np.asarray(ends, dtype=np.float64)[..., :2]
    if (
        start.ndim != 2
        or end.shape != start.shape
        or not np.all(np.isfinite(start))
        or not np.all(np.isfinite(end))
    ):
        raise ValueError("visibility endpoints must be matching finite arrays of shape (M, 2|3)")
    start_radius = np.linalg.norm(start, axis=1)
    end_radius = np.linalg.norm(end, axis=1)
    in_domain = (
        (start_radius >= INNER_RADIUS - VISIBILITY_TOLERANCE)
        & (start_radius <= OUTER_RADIUS + VISIBILITY_TOLERANCE)
        & (end_radius >= INNER_RADIUS - VISIBILITY_TOLERANCE)
        & (end_radius <= OUTER_RADIUS + VISIBILITY_TOLERANCE)
    )
    vector = end - start
    denominator = np.einsum("ij,ij->i", vector, vector)
    parameter = np.zeros(len(start), dtype=np.float64)
    nonzero = denominator > 0.0
    parameter[nonzero] = np.clip(
        -np.einsum("ij,ij->i", start[nonzero], vector[nonzero]) / denominator[nonzero],
        0.0,
        1.0,
    )
    nearest = start + parameter[:, None] * vector
    return in_domain & (np.linalg.norm(nearest, axis=1) >= INNER_RADIUS - VISIBILITY_TOLERANCE)


annulus_visibility.rule_id = VISIBILITY_RULE_ID  # type: ignore[attr-defined]


def build_annulus_neighbor_graph(cloud: NodeCloud, *, support: int):
    return build_neighbor_graph(
        cloud.xyz,
        cloud.ids,
        stencil_size=support,
        center_mask=cloud.kind == NodeKind.INTERIOR,
        edge_eligibility=annulus_visibility,
    )


def build_annulus_query_graph(cloud: NodeCloud, query: QuerySet, *, support: int) -> QueryGraph:
    points = np.asarray(cloud.xyz[:, :2], dtype=np.float64)
    ids = np.asarray(cloud.ids, dtype=np.int64)
    index = prepare_stable_neighbor_index(points, ids)
    indices = np.empty((len(query.xyz), support), dtype=np.int64)
    for row, coordinate in enumerate(query.xyz):
        selected = select_stable_neighbor_row(
            index,
            coordinate,
            stencil_size=support,
            edge_eligibility=annulus_visibility,
            numeric_policy=PHYSICAL_DISTANCE_POLICY,
        )
        indices[row] = selected.source_indices
    return QueryGraph(query.xyz, query.digest, ids[indices], indices, np.sort(ids))
