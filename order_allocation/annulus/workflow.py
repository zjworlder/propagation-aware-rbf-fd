"""Physical and observation maps on prescribed annular clouds."""

import numpy as np

from ..disk.numerics import reproduce
from ..metrics import checked_solve, field_norms, quadrature_gate
from ..rank_kernel import combine
from ..refinement import optimize
from .geometry import (
    annulus_query_set,
    build_annulus_neighbor_graph,
    build_annulus_query_graph,
)
from .methods import (
    assemble_physical,
    assemble_projection,
    local_select,
    propagation_select,
)

SUPPORT = {6: 56, 8: 90, 10: 132}


def physical(cloud, degree):
    """Build and audit a uniform row library including the boundary identities."""
    ii, bb = np.flatnonzero(cloud.kind == 0), np.flatnonzero(cloud.kind != 0)
    graph = build_annulus_neighbor_graph(cloud, support=SUPPORT[degree])
    ix = graph.neighbor_indices
    a = assemble_physical(cloud.xyz, [(degree, ii, ix)], bb)
    reproduce(cloud.xyz, cloud.xyz[ii], ix, a, ii, degree, "laplacian")
    return a, ix


def projection(cloud, n, policy="mixed"):
    if policy not in (6, 8, "mixed"):
        raise ValueError("Unknown reconstruction rule")
    rule = annulus_query_set(f"Q{n}", "opt" if n == 30 else "test", n)
    if policy == "mixed":
        high = np.sum(rule.xyz**2, axis=1) >= 0.7725
    else:
        high = np.full(len(rule.xyz), policy == 8)
    groups = []
    for degree, chosen in ((6, ~high), (8, high)):
        rows = np.flatnonzero(chosen)
        if rows.size:
            graph = build_annulus_query_graph(cloud, rule, support=SUPPORT[degree])
            groups.append((degree, rows, graph.support_indices[rows]))
    p = assemble_projection(cloud.xyz, rule.xyz, groups)
    for degree, rows, ix in groups:
        reproduce(cloud.xyz, rule.xyz[rows], ix, p, rows, degree, "identity")
    return p, rule


def masks(cloud, low, proxy, proxy_indices, training_rhs):
    """Equal high-order counts for radial, spacing, IMEX and projected-defect starts."""
    ii = np.flatnonzero(cloud.kind == 0)
    ids = cloud.ids[ii]
    xy = cloud.xyz[ii, :2]
    radial = np.sum(xy**2, axis=1) >= 0.545
    count = int(radial.sum())
    d = np.linalg.norm(cloud.xyz[proxy_indices, :2] - xy[:, None, :], axis=2).max(axis=1)
    u, _ = checked_solve(low, training_rhs, ii)
    defect = (training_rhs - proxy @ u)[ii]
    p, q = projection(cloud, 30, 6)
    rng = np.random.Generator(np.random.PCG64(602017))
    probes = (2 * rng.integers(0, 2, size=(16, len(q.xyz)), dtype=np.int8) - 1).astype(float) / 4
    rhs = (probes * np.sqrt(q.weights)[None, :]) @ p[:, ii]
    z, _ = checked_solve(low, rhs.T, ii, transpose=True)
    chosen, gains, residual = propagation_select(z.T, defect, ids, count)
    result = {"radial": radial}
    for name, selected in [
        ("spacing", np.lexsort((ids, -d))[:count]),
        ("local-imex", local_select(defect, ids, count)),
        ("propagation", chosen),
    ]:
        mask = np.zeros(len(ii), dtype=bool)
        mask[selected] = True
        result[name] = mask
    return result, dict(gains=gains, residual=residual)


def high_index_exchange(cloud, low, high, initial, calibration, projection, weights):
    """Four prescribed calibration fields, two exchanged pairs per step."""
    ii = np.flatnonzero(cloud.kind == 0)
    exact, source = calibration(cloud.xyz[ii, :2])
    return optimize(
        low[ii][:, ii],
        high[ii][:, ii],
        None,
        initial,
        projection[:, ii],
        weights,
        source,
        cloud.ids[ii],
        reference_states=exact,
    )


def evaluate(cloud, matrix, fields, query_policy="mixed"):
    """Evaluate one frozen physical operator and one reconstruction policy."""
    ii = np.flatnonzero(cloud.kind == 0)
    nodal, force = fields(cloud.xyz[:, :2])
    force[cloud.kind != 0] = 0.0
    state, checks = checked_solve(matrix, force, ii)
    rows = {}
    needs = False
    for n in (43, 57, 79):
        if n == 79 and not np.any(needs):
            break
        p, q = projection(cloud, n, query_policy)
        exact, _ = fields(q.xyz)
        signed = p @ state - exact
        rows[n] = dict(
            error=field_norms(signed, q.weights),
            signed=signed,
            weights=q.weights,
            projected_nodal=field_norms(p @ (state - nodal), q.weights),
        )
        if n >= 57:
            passed, needs = quadrature_gate(
                rows[43]["error"], rows[57]["error"], rows[79]["error"] if n == 79 else None
            )
    return dict(state=state, algebra=checks, quadrature=rows, passed=passed, triggered=needs)


def mixed_operator(cloud, low, high, interior_mask):
    ii = np.flatnonzero(cloud.kind == 0)
    mask = np.zeros(len(cloud.ids), dtype=bool)
    mask[ii] = interior_mask
    return combine(low, high, mask)
