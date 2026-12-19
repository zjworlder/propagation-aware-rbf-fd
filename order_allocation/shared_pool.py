"""Generate one pool for both objectives, then select independently on that pool."""

import numpy as np
from scipy.sparse import diags

from .rank_kernel import BLOCKS, Screen, combine, factor_solution, gram, local_imex


def require(ok, message):
    if not ok:
        raise ValueError(message)


class SharedScreen(Screen):
    def __init__(self, low, high, mask, P0, F, target):
        super().__init__(low, high, mask, P0, F, target)
        self.unwhitener = np.linalg.inv(self.W)

    def scores(self, packed):
        n, k = packed.shape
        sign = np.repeat([1.0, -1.0], k // 2)
        matrices = (
            np.eye(k)[None] + sign[None, :, None] * self.M[packed[:, :, None], packed[:, None, :]]
        )
        singular = np.linalg.svd(matrices, compute_uv=False)
        good = (singular[:, -1] > 0) & (singular[:, 0] <= 1e8 * singular[:, -1])
        result = np.full((n, 2), np.inf)
        if not np.any(good):
            return result
        rows = packed[good]
        updates = np.linalg.solve(matrices[good], sign[None, :, None] * self.S[rows])
        H = self.H[rows]
        G = self.G[rows[:, :, None], rows[:, None, :]]
        transposed = updates.transpose(0, 2, 1)
        cross = H.transpose(0, 2, 1) @ updates
        spectral_gram = self.J - cross - cross.transpose(0, 2, 1) + transposed @ G @ updates
        symmetric = (spectral_gram + spectral_gram.transpose(0, 2, 1)) / 2
        diag = np.einsum("ij,pik,kj->pj", self.unwhitener, symmetric, self.unwhitener)
        require(np.isfinite(diag).all() and np.min(diag) > -1e-16, "Invalid error Gram diagonal")
        result[good, 0] = np.sqrt(np.maximum(diag, 0)).mean(axis=1)
        result[good, 1] = np.linalg.eigvalsh(symmetric)[:, -1]
        return result


def packet(add, drop):
    return tuple(sorted(map(int, add))) + tuple(sorted(map(int, drop)))


def fixed_pool(screen, ids, seed):
    rng = np.random.default_rng(seed)
    adds, rank_a = screen.row_proposals(screen.add, 1.0, ids)
    drops, rank_d = screen.row_proposals(screen.drop, -1.0, ids)
    scored = {(): (float(np.mean(screen.base_training)), 1.0)}
    per_block = {}

    def evaluate(packets):
        novel = sorted(packets.difference(scored))
        for start in range(0, len(novel), 128):
            part = novel[start : start + 128]
            values = screen.scores(np.asarray(part, dtype=np.intp))
            scored.update((p, tuple(map(float, v))) for p, v in zip(part, values, strict=True))

    def best(packets, column):
        return min(packets, key=lambda p: (scored[p][column], p))

    for k in BLOCKS:
        before = len(scored)
        initial = {packet(rank_a[:k], rank_d[:k])}
        for prefix in (24, 72, 256):
            for _ in range(256):
                initial.add(
                    packet(
                        rng.choice(adds[:prefix], k, replace=False),
                        rng.choice(drops[:prefix], k, replace=False),
                    )
                )
        evaluate(initial)
        for column in (0, 1):
            current = best(initial, column)
            for _ in range(4):
                variants = {current}
                for offset, source in ((0, adds[:96]), (k, drops[:96])):
                    replacements = np.setdiff1d(source, current[offset : offset + k])
                    for row in range(offset, offset + k):
                        for extra in replacements:
                            replace = list(current)
                            replace[row] = int(extra)
                            variants.add(packet(replace[:k], replace[k:]))
                evaluate(variants)
                current = best(variants, column)
        per_block[str(k)] = len(scored) - before
    return scored, per_block


def selected_mask(anchor, packed):
    k = len(packed) // 2
    out = anchor.copy()
    out[list(packed[:k])] = True
    out[list(packed[k:])] = False
    require(out.sum() == 652 and np.count_nonzero(out != anchor) == 2 * k, "Exchange cardinality")
    return out


def train(low, proxy, high, ii, bb, ids, F_full, projection, weights, seed):
    require(F_full.shape == (1504, 12) and np.all(F_full[bb] == 0.0), "Training RHS scope")
    low, proxy, high = (a[ii][:, ii] for a in (low, proxy, high))
    F = F_full[ii]
    P = diags(np.sqrt(weights)) @ projection[:, ii]
    anchor, _ = local_imex(low, proxy, F, ids[ii], 652)
    _, U8 = factor_solution(proxy, F)
    target = P @ U8
    screen = SharedScreen(low, high, anchor, P, F, target)
    scored, block = fixed_pool(screen, ids[ii], seed)
    bank = sorted(scored)
    width = 2 * max(BLOCKS)
    edits = np.full((len(bank), width), -1, dtype=np.int32)
    for index, p in enumerate(bank):
        edits[index, : len(p)] = p
    scores = np.asarray([scored[p] for p in bank])
    require(
        np.array_equal(np.isfinite(scores[:, 0]), np.isfinite(scores[:, 1])),
        "Asymmetric admission",
    )
    results = {}
    for criterion, column in (("mean", 0), ("spectral", 1)):
        index = int(np.argmin(scores[:, column]))
        packed = bank[index]
        m = selected_mask(anchor, packed)
        _, u = factor_solution(combine(low, high, m), F)
        E = P @ u - target
        metrics = (
            float(np.mean(np.linalg.norm(E, axis=0))),
            float(np.linalg.eigvalsh(gram(E @ screen.W))[-1]),
        )
        require(
            abs(metrics[0] - scores[index, 0]) <= 1e-10
            and abs(metrics[1] - scores[index, 1]) <= 1e-8,
            "Score disagreement on direct refactor",
        )
        out = np.zeros(len(ids), dtype=bool)
        out[ii] = m
        results[criterion] = {
            "mask": out,
            "candidate_index": index,
            "direct_scores": metrics,
            "ids_add": ids[ii[list(packed[: len(packed) // 2])]].tolist(),
            "ids_drop": ids[ii[list(packed[len(packed) // 2 :])]].tolist(),
        }
    initial = np.zeros(len(ids), dtype=bool)
    initial[ii] = anchor
    return {
        "results": results,
        "edits": edits,
        "scores": scores,
        "per_block": block,
        "anchor": initial,
    }
