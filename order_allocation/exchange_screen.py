"""Shortlist-based rank-four exchange screening."""

import heapq
import itertools
import time

import numpy as np
from scipy.sparse.linalg import splu


def assess(A, D, P, U, E, w, mask, ids):
    start = time.perf_counter()
    cpu = time.process_time()
    fac = splu(A.tocsc())
    inverse = fac.solve(np.eye(len(mask)))
    M = D @ inverse
    V = P @ inverse
    baseline = (E.T * w) @ E
    values, vectors = np.linalg.eigh((baseline + baseline.T) * 0.5)
    if values[0] <= 0 or values[-1] / values[0] > 1e12:
        raise ValueError("Degenerate frozen normalization")
    whitening = (vectors * (1 / np.sqrt(values))) @ vectors.T
    E = E @ whitening
    DU = D @ (U @ whitening)
    J = (E.T * w) @ E
    G = (V.T * w) @ V
    H = (V.T * w) @ E
    if np.max(np.abs(J - np.eye(4))) > 1e-8:
        raise ValueError("Frozen normalization failed")
    add = np.flatnonzero(~mask)
    rem = np.flatnonzero(mask)
    # Fixed-size max-heaps via negated lexicographic keys preserve deterministic ties.
    worst_heap = []
    trace_heap = []

    def offer(heap, key, a, b):
        item = (tuple(-float(v) for v in key), int(a), int(b))
        if len(heap) < 48:
            heapq.heappush(heap, item)
        elif item[0] > heap[0][0]:
            heapq.heapreplace(heap, item)

    rank2_tested = rank2_eligible = 0
    for batch in np.array_split(add, max(1, (len(add) + 11) // 12)):
        a = np.broadcast_to(batch[:, None], (len(batch), len(rem))).ravel()
        b = np.tile(rem, len(batch))
        rank2_tested += len(a)
        B = np.empty((len(a), 2, 2))
        B[:, 0, 0] = 1 + M[a, a]
        B[:, 0, 1] = M[a, b]
        B[:, 1, 0] = -M[b, a]
        B[:, 1, 1] = 1 - M[b, b]
        cond = np.linalg.cond(B)
        ok = np.isfinite(cond) & (cond <= 1e8)
        a, b, B = a[ok], b[ok], B[ok]
        rank2_eligible += len(a)
        if not len(a):
            continue
        rhs = np.stack((DU[a], -DU[b]), axis=1)
        x = np.linalg.solve(B, rhs)
        hh = np.stack((H[a], H[b]), axis=1)
        gg = np.empty((len(a), 2, 2))
        gg[:, 0, 0] = G[a, a]
        gg[:, 0, 1] = G[a, b]
        gg[:, 1, 0] = G[b, a]
        gg[:, 1, 1] = G[b, b]
        change = np.einsum("nki,nkj->nij", hh, x)
        quad = np.einsum("nki,nkl,nlj->nij", x, gg, x)
        grams = J - change - change.transpose(0, 2, 1) + quad
        eig = np.linalg.eigvalsh((grams + grams.transpose(0, 2, 1)) * 0.5)[:, -1]
        traces = np.trace(grams, axis1=1, axis2=2)
        for i in range(len(a)):
            if not np.isfinite(eig[i]) or not np.isfinite(traces[i]):
                continue
            av, bv = int(a[i]), int(b[i])
            aid, bid = int(ids[av]), int(ids[bv])
            offer(worst_heap, (eig[i], traces[i], aid, bid), av, bv)
            if eig[i] <= 1.01:
                offer(trace_heap, (traces[i], eig[i], aid, bid), av, bv)
    shortlist = sorted(
        {(item[1], item[2]) for item in worst_heap + trace_heap},
        key=lambda pair: (int(ids[pair[0]]), int(ids[pair[1]])),
    )
    # Multiple pairings of the same two additions/removals represent one matrix.
    compound = set()
    for first, second in itertools.combinations(shortlist, 2):
        a, b = first
        c, d = second
        if a == c or b == d:
            continue
        adds = tuple(sorted((a, c), key=lambda i: int(ids[i])))
        removes = tuple(sorted((b, d), key=lambda i: int(ids[i])))
        compound.add(adds + removes)
    combinations = sorted(compound, key=lambda ix: tuple(int(ids[i]) for i in ix))
    conditioned = nonincrease = strict = 0
    best = None
    for indices in combinations:
        j = np.array(indices)
        sign = np.array([1.0, 1.0, -1.0, -1.0])
        B = np.eye(4) + sign[:, None] * M[np.ix_(j, j)]
        cond = np.linalg.cond(B)
        if not np.isfinite(cond) or cond > 1e8:
            continue
        conditioned += 1
        x = np.linalg.solve(B, sign[:, None] * DU[j])
        h = H[j]
        change = h.T @ x
        trial = J - change - change.T + x.T @ G[np.ix_(j, j)] @ x
        trial = (trial + trial.T) * 0.5
        eig = float(np.linalg.eigvalsh(trial)[-1])
        trace = float(np.trace(trial))
        if not np.isfinite(eig) or not np.isfinite(trace):
            raise ArithmeticError("nonfinite rank-4 score")
        nonincrease += int(eig <= 1 + 1e-10)
        strict += int(eig < 1 - 1e-12)
        key = (eig, trace, *(int(ids[i]) for i in indices))
        if best is None or key < best:
            best = key
    return dict(
        rank2_pairs_tested=rank2_tested,
        rank2_conditioned=rank2_eligible,
        rank2_worst_shortlist_count=len(worst_heap),
        rank2_trace_shortlist_count=len(trace_heap),
        rank2_deduplicated_shortlist_count=len(shortlist),
        compound_distinct_combinations=len(combinations),
        compound_conditioned_tested=conditioned,
        compound_nonincrease_count=nonincrease,
        compound_strict_improvement_count=strict,
        best=None
        if best is None
        else dict(
            worst_ratio_squared=best[0],
            trace=best[1],
            add_ids=list(best[2:4]),
            remove_ids=list(best[4:6]),
        ),
        scope="shortlist-restricted, not exhaustive over all rank-4 exchanges",
        local_wall_seconds=time.perf_counter() - start,
        local_cpu_seconds=time.process_time() - cpu,
    )
