"""Four-branch annular training loop. No evaluation loads enter this module.

The compact implementation retains scientific checks and a per-trial history.
The caller separately measures full-process time and evaluates the selected cloud.
"""

import time
from types import SimpleNamespace

import numpy as np

from ..annulus.geometry import (
    annulus_query_set,
    annulus_visibility,
    build_annulus_neighbor_graph,
    build_annulus_query_graph,
)
from ..disk.numerics import reproduce
from .controller import (
    BRANCHES,
    annulus_scales,
    pair_spacing_legal,
    propose_topology,
    select_candidate,
)
from .gradient import CompactWork, common_direction, coordinate_gradients
from .training import assemble_fixed, solve_training


def _changed(parent, ids, points, query, intermediate=None):
    ids = np.asarray(ids, dtype=np.int64)
    xy = np.asarray(points, dtype=float)
    if not (
        1472 <= len(ids) <= 1536
        and xy.shape == (len(ids), 2)
        and len(np.unique(ids)) == len(ids)
        and np.isfinite(xy).all()
    ):
        raise ValueError("Invalid candidate geometry or size")
    by_id = {int(v): i for i, v in enumerate(ids)}
    kind = np.zeros(len(ids), dtype=parent.kind.dtype)
    for b in np.flatnonzero(parent.kind != 0):
        j = by_id.get(int(parent.ids[b]))
        if j is None or not np.array_equal(xy[j], parent.xyz[b, :2]):
            raise ValueError("Protected boundary changed")
        kind[j] = parent.kind[b]
    r = np.linalg.norm(xy[kind == 0], axis=1)
    if np.any((r <= 0.3) | (r >= 1)):
        raise ValueError("Interior outside annulus")
    if not pair_spacing_legal(parent.ids, parent.xyz[:, :2], ids, xy, 0.3):
        raise ValueError("Parent-relative spacing")
    if set(map(tuple, xy)).intersection(map(tuple, query.xyz)):
        raise ValueError("Query collision")
    for previous in (parent, intermediate):
        if previous is None:
            continue
        old = [i for i, v in enumerate(previous.ids) if v in by_id and previous.kind[i] == 0]
        new = [by_id[previous.ids[i]] for i in old]
        if not annulus_visibility(previous.xyz[old, :2], xy[new]).all():
            raise ValueError("Movement crosses the hole")
    return SimpleNamespace(ids=ids.copy(), xyz=np.column_stack((xy, np.zeros(len(xy)))), kind=kind)


def _train(cloud, query):
    ii = np.flatnonzero(cloud.kind == 0)
    g = build_annulus_neighbor_graph(cloud, support=56)
    qg = build_annulus_query_graph(cloud, query, support=56)
    a, p = assemble_fixed(cloud.xyz, ii, g.neighbor_indices, query.xyz, qg.support_indices)
    reproduce(cloud.xyz, cloud.xyz[ii], g.neighbor_indices, a, ii, 6, "laplacian")
    reproduce(
        cloud.xyz, query.xyz, qg.support_indices, p, np.arange(len(query.xyz)), 6, "identity"
    )
    state = solve_training(cloud.xyz, query.xyz, query.weights, ii, a, p)
    return SimpleNamespace(cloud=cloud, query=query, physical=g, observation=qg, A=a, P=p, **state)


def _step(s):
    work = CompactWork()
    g = coordinate_gradients(
        s.cloud,
        s.physical,
        s.observation,
        s.U,
        s.E,
        s.query.weights,
        s.Lambda,
        s.interior,
        s.A,
        s.P,
        work,
    )
    _, rho = annulus_scales(s.cloud.xyz[:, :2], s.interior)
    records = {}
    result, d = common_direction(g["total"], s.Jcols, rho, records.__setitem__)
    return d, dict(solver=result, operations=work.counts, parity_max=g["parity_max"])


def edit_annulus(parent, cycles=4):
    """Apply up to four joint edit cycles; return geometry, training state and trial history."""
    if not isinstance(cycles, int) or not 1 <= cycles <= 4 or not 1472 <= len(parent.ids) <= 1536:
        raise ValueError("Expected an annulus parent in the configured node range")
    query = annulus_query_set("Q30", "opt", 30)
    reserved = int(max(parent.ids))
    current = _train(parent, query)
    history = []
    for cycle in range(cycles):
        entries, candidates = [], []
        cloud = current.cloud
        for order, (deletions, births) in enumerate(BRANCHES):
            start = time.perf_counter()
            if reserved > np.iinfo(np.int64).max - births:
                raise OverflowError("Stable ID range exhausted")
            assigned = np.arange(reserved + 1, reserved + births + 1, dtype=np.int64)
            reserved += births
            record = dict(branch=order, reserved=assigned, selected=False)
            entries.append(record)
            try:
                training = current
                if order:
                    trial = propose_topology(
                        cloud.xyz[:, :2],
                        cloud.ids,
                        current.interior,
                        current.Lambda,
                        current.F,
                        query.xyz,
                        query.weights,
                        current.E,
                        deletions,
                        assigned,
                    )
                    if trial is None:
                        record["status"] = "insufficient admissible insertions"
                        continue
                    updated = _changed(cloud, trial["ids"], trial["points"], query)
                    training = _train(updated, query)
                temp = training.cloud
                record["intermediate_losses"] = training.Jcols
                d, checks = _step(training)
                record["direction"] = checks
                if d is None:
                    record["status"] = "no common descent direction"
                    continue
                if np.any(d[temp.kind != 0]) or (np.linalg.norm(d, axis=1) > 0).sum() < 2:
                    raise ValueError("Invalid displacement")
                moved = _changed(cloud, temp.ids, temp.xyz[:, :2] + d, query, temp)
                result = _train(moved, query)
                record.update(status="evaluated", final_losses=result.Jcols)
                candidates.append((len(moved.ids), result.Jcols, order, (order, result)))
            except (ValueError, ArithmeticError, np.linalg.LinAlgError, RuntimeError) as exc:
                record.update(status="rejected", reason=str(exc))
            finally:
                record["wall_seconds"] = time.perf_counter() - start
        best = select_candidate(current.Jcols, candidates)
        history.append(dict(cycle=cycle + 1, parent_losses=current.Jcols, trials=entries))
        if best is None:
            break
        order, current = best
        entries[order]["selected"] = True
    return current, history
