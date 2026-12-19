"""Bind the unit-disk case to the frozen standard RBF-FD graph interfaces."""

import numpy as np

from meshless_cloud.operators.neighbors import (
    PHYSICAL_DISTANCE_POLICY,
    build_neighbor_graph,
    prepare_stable_neighbor_index,
    select_stable_neighbor_row,
)

from .query import QueryGraph

BOUNDARY_NODES = 145
MAX_CLOUD_NODES = 1536
TRAINING_ORDER = 30
MAX_GRADIENT_ROWS = MAX_CLOUD_NODES - BOUNDARY_NODES + TRAINING_ORDER**2


def disk_visibility(starts, ends):
    """All segments between points in the closed convex disk stay inside."""
    a = np.asarray(starts, dtype=np.float64)
    b = np.asarray(ends, dtype=np.float64)
    if a.shape != b.shape or a.ndim not in (1, 2) or a.shape[-1] not in (2, 3):
        raise ValueError("Disk visibility requires paired xy or planar xyz endpoints")
    if a.shape[-1] == 3 and (np.any(a[..., 2] != 0) or np.any(b[..., 2] != 0)):
        raise ValueError("Disk visibility received off-plane endpoints")
    limit = 1.0 + 2.0e-12
    return (np.linalg.norm(a, axis=-1) <= limit) & (np.linalg.norm(b, axis=-1) <= limit)


def disk_physical_graph(cloud, *, support):
    return build_neighbor_graph(
        cloud.xyz,
        cloud.ids,
        stencil_size=support,
        center_mask=cloud.kind == 0,
        edge_eligibility=disk_visibility,
    )


def disk_query_graph(cloud, query, *, support):
    index = prepare_stable_neighbor_index(cloud.xyz[:, :2], cloud.ids)
    indices = np.empty((len(query.xyz), support), dtype=np.int64)
    for row, point in enumerate(query.xyz):
        indices[row] = select_stable_neighbor_row(
            index,
            point,
            stencil_size=support,
            edge_eligibility=disk_visibility,
            numeric_policy=PHYSICAL_DISTANCE_POLICY,
        ).source_indices
    return QueryGraph(query.xyz, query.digest, cloud.ids[indices], indices, np.sort(cloud.ids))
