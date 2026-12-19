"""Disk operator assembly and row audits, independent of training fields."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse

PHYSICAL_POLICIES = ((6, 56), (8, 90), (10, 132))
QUERY_POLICIES = {6: 56, 8: 90}


@dataclass(frozen=True)
class Operator:
    matrix: object
    audit: dict
    graph_data: dict


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _identity(cloud):
    ids = np.asarray(cloud.ids)
    xyz = np.asarray(cloud.xyz)
    kind = np.asarray(cloud.kind)
    _require(ids.shape == (1504,) and len(np.unique(ids)) == 1504, "invalid parent IDs")
    _require(
        xyz.shape == (1504, 3) and np.isfinite(xyz).all() and np.all(xyz[:, 2] == 0),
        "invalid planar parent",
    )
    interior = np.flatnonzero(kind == 0)
    boundary = np.flatnonzero(kind != 0)
    radius = np.linalg.norm(xyz[:, :2], axis=1)
    _require(len(boundary) == 145 and len(interior) == 1359, "unexpected disk node counts")
    _require(
        np.all(radius[interior] < 1) and np.all(np.abs(radius[boundary] - 1) <= 2e-12),
        "invalid unit disk geometry",
    )
    return interior, boundary


def make_parent(case, seed=94128001):
    """Build the deterministic disk parent and validate its geometry."""
    cloud = case.disk_cloud(seed)
    _identity(cloud)
    return cloud


def _graph_check(cloud, centers, indices, support_ids, visibility, support):
    indices = np.asarray(indices)
    _require(
        indices.shape == (len(centers), support) and np.issubdtype(indices.dtype, np.integer),
        "support shape",
    )
    _require(np.all((indices >= 0) & (indices < len(cloud.ids))), "support index bounds")
    _require(np.array_equal(support_ids, cloud.ids[indices]), "support IDs")
    _require(all(len(np.unique(row)) == support for row in indices), "duplicate support")
    starts = np.repeat(np.asarray(centers)[:, :2], support, axis=0)
    ends = cloud.xyz[indices.ravel(), :2]
    _require(np.all(visibility(starts, ends)), "unit disk visibility")


def _audit(common, cloud, centers, indices, matrix, rows, degree, kind):
    defect, rank = common.reproduce(cloud.xyz, centers, indices, matrix, rows, degree, kind)
    defect = np.asarray(defect)
    _require(
        defect.shape == (len(rows),) and np.isfinite(defect).all() and np.max(defect) <= 1e-10,
        "moment audit",
    )
    _require(np.isfinite(rank) and 0 < rank <= 1, "rank audit")
    return {
        "max_normalized_moment_defect": float(np.max(defect)),
        "min_sigma_ratio": float(rank),
        "rows": int(len(rows)),
        "degree": degree,
    }


def build_physical_operators(cloud, bindings, common, degrees=(6, 8, 10)):
    """Assemble q6/56, q8/90, q10/132 on the identical parent cloud.

    Each result has an exact boundary identity and a full rank/moment audit;
    graph data is returned to let the caller store independently verifiable evidence.
    """
    ii, bb = _identity(cloud)
    ids0 = cloud.ids.copy()
    xyz0 = cloud.xyz.copy()
    kind0 = cloud.kind.copy()
    result = {}
    if not degrees or set(degrees).difference({6, 8, 10}):
        raise ValueError("Unknown degree in physical library")
    for degree, support in PHYSICAL_POLICIES:
        if degree not in degrees:
            continue
        graph = bindings.disk_physical_graph(cloud, support=support)
        _require(np.array_equal(graph.center_ids, cloud.ids[ii]), "physical center IDs")
        idx = graph.neighbor_indices
        _graph_check(
            cloud, cloud.xyz[ii], idx, graph.neighbor_ids, bindings.disk_visibility, support
        )
        rows = list(bb)
        cols = list(bb)
        values = [1.0] * len(bb)
        for row, neighbors in zip(ii, idx, strict=True):
            weights = common.compute_weights(
                cloud.xyz[row, :2], cloud.xyz[neighbors, :2], ("dxx", "dyy"), degree=degree
            )
            _require(
                all(
                    np.isfinite(v.reproduction_residual) and v.reproduction_residual <= 1e-10
                    for v in weights.values()
                ),
                "local moment residual",
            )
            v = -(weights["dxx"].weights + weights["dyy"].weights)
            _require(np.isfinite(v).all() and len(v) == support, "nonfinite physical weights")
            rows.extend([int(row)] * support)
            cols.extend(neighbors.tolist())
            values.extend(v.tolist())
        A = sparse.csr_matrix((values, (rows, cols)), shape=(len(ids0), len(ids0)))
        A.sum_duplicates()
        A.eliminate_zeros()
        A.sort_indices()
        boundary = A[bb].tocoo()
        _require(
            np.array_equal(boundary.row, np.arange(len(bb)))
            and np.array_equal(boundary.col, bb)
            and np.array_equal(boundary.data, np.ones(len(bb))),
            "boundary is not exact identity",
        )
        audit = _audit(common, cloud, cloud.xyz[ii, :2], idx, A, ii, degree, "laplacian")
        audit.update(support=support, boundary_identity_count=int(len(bb)))
        _require(
            np.array_equal(ids0, cloud.ids)
            and np.array_equal(xyz0, cloud.xyz)
            and np.array_equal(kind0, cloud.kind),
            "parent mutated",
        )
        result[degree] = Operator(
            A,
            audit,
            {
                "center_indices": ii.copy(),
                "center_ids": graph.center_ids.copy(),
                "neighbor_indices": idx.copy(),
                "neighbor_ids": graph.neighbor_ids.copy(),
            },
        )
    return result


def build_query_operator(cloud, case, bindings, common, order, *, degree=None, high_count=None):
    """Return Q30/Q43/Q57/Q79 P and quadrature using q6, q8, or radial budget.

    Specify exactly one of degree=6/8 or high_count in [0, order**2]. The
    latter assigns q8 to the highest squared radii; exact ties use query index.
    This deterministic geometry-only rule never reads field values or truth.
    """
    _identity(cloud)
    _require(order in (30, 43, 57, 79), "unsupported quadrature order")
    _require((degree is None) != (high_count is None), "choose one fixed degree or high_count")
    from .query import QuerySet

    query = case.disk_query_set(f"Q{order}", "opt" if order == 30 else "test", order)
    n = len(query.xyz)
    _require(
        n == order**2
        and np.isfinite(query.xyz).all()
        and np.isfinite(query.weights).all()
        and np.all(query.weights > 0)
        and np.all(np.sum(query.xyz[:, :2] ** 2, axis=1) <= 1 + 2e-12),
        "invalid query",
    )
    if degree is not None:
        _require(degree in QUERY_POLICIES, "unsupported query degree")
        high = np.full(n, degree == 8, dtype=bool)
    else:
        _require(
            isinstance(high_count, (int, np.integer))
            and not isinstance(high_count, (bool, np.bool_))
            and 0 <= high_count <= n,
            "invalid high_count",
        )
        high = np.zeros(n, dtype=bool)
        rank = np.lexsort((np.arange(n), -np.sum(query.xyz[:, :2] ** 2, axis=1)))
        high[rank[: int(high_count)]] = True
    rr = []
    cc = []
    vv = []
    audits = {}
    graph_data = {}
    for deg, mask in ((6, ~high), (8, high)):
        selected = np.flatnonzero(mask)
        if not len(selected):
            continue
        subset = QuerySet(
            f"Q{order}-q{deg}",
            "opt" if order == 30 else "test",
            query.xyz[selected],
            query.weights[selected],
        )
        graph = bindings.disk_query_graph(cloud, subset, support=QUERY_POLICIES[deg])
        idx = graph.support_indices
        _graph_check(
            cloud,
            subset.xyz,
            idx,
            graph.support_ids,
            bindings.disk_visibility,
            QUERY_POLICIES[deg],
        )
        part = common.query_matrix(cloud, subset, graph, deg, QUERY_POLICIES[deg]).tocsr()
        _require(
            part.shape == (len(selected), len(cloud.ids)) and np.isfinite(part.data).all(),
            "invalid query matrix",
        )
        audits[deg] = _audit(
            common, cloud, subset.xyz, idx, part, np.arange(len(selected)), deg, "identity"
        )
        audits[deg]["support"] = QUERY_POLICIES[deg]
        coo = part.tocoo()
        rr.append(selected[coo.row])
        cc.append(coo.col)
        vv.append(coo.data)
        graph_data[deg] = {
            "query_rows": selected,
            "support_indices": idx.copy(),
            "support_ids": graph.support_ids.copy(),
        }
    P = sparse.csr_matrix(
        (np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))), shape=(n, len(cloud.ids))
    )
    P.sum_duplicates()
    P.eliminate_zeros()
    P.sort_indices()
    return {
        "operator": Operator(
            P,
            {"groups": audits, "q8_rows": int(high.sum()), "q6_rows": int((~high).sum())},
            graph_data,
        ),
        "xyz": query.xyz.copy(),
        "weights": query.weights.copy(),
        "q8_mask": high,
    }
