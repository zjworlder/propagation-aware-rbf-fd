"""Disk allocation using calibration data only, followed by separate field evaluation.

The disk selectors have a fixed experimental scope. For a small independent
algebra example, run examples/row_exchange.py after installing this package.
"""

import time

import numpy as np

from ..metrics import checked_solve, field_norms, quadrature_gate
from ..rank_kernel import combine, local_imex
from ..selector import select
from ..shared_pool import train
from . import build_physical_operators, build_query_operator, disk_cloud
from .case import disk_query_set
from .fields import evaluate


def allocate(seed, policy):
    """Construct a disk and allocate physical rows, without any evaluation loads.

    Policies: compound, imex12, imex4, radial, pool, q8, q10. Timings here cover
    functions only. External cold timing also includes initialization and output.
    """
    if policy not in ("compound", "imex12", "imex4", "radial", "pool", "q8", "q10"):
        raise ValueError("Unknown policy")
    start = time.perf_counter()
    cloud = disk_cloud(seed)
    ii, bb = np.flatnonzero(cloud.kind == 0), np.flatnonzero(cloud.kind != 0)
    degrees = {"q8": (8,), "q10": (10,), "radial": (6, 10)}.get(policy, (6, 8, 10))
    bank = build_physical_operators(cloud, degrees)
    lo, proxy, hi = [bank[q].matrix if q in bank else None for q in (6, 8, 10)]
    masks, operators, detail = {}, {}, {}
    if policy in ("q8", "q10"):
        operators[policy] = proxy if policy == "q8" else hi
    elif policy == "radial":
        radius2 = np.sum(cloud.xyz[ii, :2] ** 2, axis=1)
        mask = np.zeros(len(cloud.ids), bool)
        mask[ii[np.lexsort((cloud.ids[ii], -radius2))[:652]]] = True
        masks[policy] = mask
    else:
        _, f = evaluate(cloud.xyz, "training")
        f[bb] = 0.0
        if policy in ("imex12", "imex4"):
            n = 12 if policy == "imex12" else 4
            local, rms = local_imex(lo[ii][:, ii], proxy[ii][:, ii], f[ii, :n], cloud.ids[ii], 652)
            mask = np.zeros(len(cloud.ids), bool)
            mask[ii] = local
            masks[policy], detail["rms"] = mask, rms
        else:
            q = build_query_operator(cloud, 30, degree=8)
            p, w = q["operator"].matrix, q["weights"]
            if policy == "compound":
                detail = select(lo, proxy, hi, ii, bb, cloud.ids, cloud.xyz, f, p, w, seed=seed)
                masks[policy] = detail["candidate_mask"]
            else:
                detail = train(lo, proxy, hi, ii, bb, cloud.ids, f, p, w, seed)
                masks = {k: v["mask"] for k, v in detail["results"].items()}
    for key, m in masks.items():
        if m.sum() != 652 or m[bb].any():
            raise ValueError("Interior row count mismatch")
        operators[key] = combine(lo, hi, m)
    return dict(
        cloud=cloud,
        masks=masks,
        operators=operators,
        detail=detail,
        preparation_wall=time.perf_counter() - start,
    )


def evaluate_frozen(cloud, matrix, fields):
    """fields(xy) returns (exact, forcing) with one column per independent load."""
    ii, bb = np.flatnonzero(cloud.kind == 0), np.flatnonzero(cloud.kind != 0)
    nodal, f = fields(cloud.xyz[:, :2])
    f[bb] = 0.0
    state, algebra = checked_solve(matrix, f, ii)
    rows = {}
    needs = False
    for n in (43, 57, 79):
        if n == 79 and not np.any(needs):
            break
        rule = disk_query_set(f"Q{n}", "test", n)
        high_count = int(np.count_nonzero(np.sum(rule.xyz**2, axis=1) >= 0.7725))
        q = build_query_operator(cloud, n, high_count=high_count)
        p, w = q["operator"].matrix, q["weights"]
        truth, _ = fields(q["xyz"])
        signed = p @ state - truth
        rows[n] = dict(
            error=field_norms(signed, w),
            signed=signed,
            projected_nodal=field_norms(p @ (state - nodal), w),
            weights=w,
        )
        if n >= 57:
            passed, needs = quadrature_gate(
                rows[43]["error"], rows[57]["error"], rows[79]["error"] if n == 79 else None
            )
    return dict(state=state, algebra=algebra, quadrature=rows, passed=passed, triggered=needs)
