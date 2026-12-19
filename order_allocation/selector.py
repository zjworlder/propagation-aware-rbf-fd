"""Choose one rank-matched candidate using its training contraction and error."""

import time

import numpy as np
from scipy.sparse import diags

from .rank_kernel import factor_solution, fit, local_imex

STARTS = ("local-imex", "radial")
SEED = 94128004


def select(
    low,
    proxy,
    high,
    interior,
    boundary,
    ids,
    xyz,
    F_train,
    P30,
    w30,
    assess=None,
    K=652,
    *,
    seed=SEED,
):
    """Use the parent identifier as seed. The second start uses seed + 1."""
    start = time.perf_counter()
    ii, bb = interior, boundary
    if (
        K != 652
        or F_train.shape != (1504, 12)
        or np.any(F_train[bb])
        or len(ii) != 1359
        or len(bb) != 145
    ):
        raise ValueError("Incorrect frozen allocation scope")
    lhs, q8, high = (a[ii][:, ii] for a in (low, proxy, high))
    F = F_train[ii]
    P = diags(np.sqrt(w30)) @ P30[:, ii]
    imex_mask, score = local_imex(lhs, q8, F[:, :4], ids[ii], K)
    _, U8 = factor_solution(q8, F)
    radius = np.sum(xyz[ii, :2] ** 2, axis=1)
    initial = {}
    for tag, criterion in zip(STARTS, (score, radius), strict=True):
        m = np.zeros(len(ii), dtype=bool)
        m[np.lexsort((ids[ii], -criterion))[:K]] = True
        initial[tag] = m
    initial["local-imex"] = imex_mask
    reference = P @ U8
    evidence = {}
    candidates = {}
    for j, tag in enumerate(STARTS):
        candidates[tag], evidence[tag] = fit(
            lhs, high, P, F, reference, ids[ii], initial[tag], np.random.default_rng(seed + j)
        )
        m = candidates[tag]
        changed = ids[ii][m != initial[tag]]
        if len(changed) != evidence[tag]["rank_bound"] or m.sum() != K:
            raise ValueError("Matched allocation changed the fixed selection budget")
    incumbent = min(np.linalg.norm(v["train_before"]) for v in evidence.values())
    eligible = [
        tag
        for tag in STARTS
        if evidence[tag]["strict_train_gate"]
        and np.linalg.norm(evidence[tag]["train_after"]) < incumbent
    ]
    if not eligible:
        raise ValueError("No strict candidate improves on both anchor training norms")
    preferred = min(eligible, key=lambda tag: (evidence[tag]["direct_spectrum"][-1], tag))
    selected = candidates[preferred]

    def global_mask(m):
        z = np.zeros(len(ids), dtype=bool)
        z[ii[m]] = True
        return z

    step = evidence[preferred]
    return {
        "radial_mask": global_mask(initial["radial"]),
        "local_imex_mask": global_mask(initial["local-imex"]),
        "candidate_mask": global_mask(selected),
        "interior_indices": ii,
        "boundary_indices": bb,
        "local_imex_rms_scores": score,
        "anchor_decision": preferred,
        "all_training_candidates": evidence,
        "stronger_anchor_training_norm": float(incumbent),
        "eligible_anchors": eligible,
        "steps": [
            {
                "accepted": True,
                "start": preferred,
                "ids_add": step["ids_add"],
                "ids_drop": step["ids_drop"],
                "predicted": step["screen_max_squared_ratio"],
                "direct": step["direct_spectrum"][-1],
            }
        ],
        "wall_seconds": time.perf_counter() - start,
    }
