import time

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu

K = 652
BLOCKS = (6, 8, 12)
CAP = 1 - 1e-12


def combine(low, high, mask):
    p = mask.astype(float)
    return (diags(1 - p) @ low + diags(p) @ high).tocsr()


def factor_solution(A, F):
    fac = splu(A.tocsc())
    u = fac.solve(F)
    if not np.isfinite(u).all() or np.max(np.abs(A @ u - F)) > 1e-10:
        raise ArithmeticError("Original algebraic residual gate")
    return fac, u


def local_imex(low, proxy, F, ids, budget):
    """Rank rows by the RMS defect of the proxy operator on the low-order solution.

    Inputs refer to eligible rows only; the caller chooses the training columns.
    Ties are resolved by increasing stable row ID.
    """
    _, u = factor_solution(low, F)
    score = np.sqrt(np.mean((F - proxy @ u) ** 2, axis=1))
    if not np.isfinite(score).all() or not 0 <= budget <= len(score):
        raise ValueError("Invalid IMEX score or budget")
    mask = np.zeros(len(score), dtype=bool)
    mask[np.lexsort((ids, -score))[:budget]] = True
    return mask, score


def gram(E):
    Q = E.T @ E
    return (Q + Q.T) / 2


class Screen:
    def __init__(self, low, high, mask, P0, F, target):
        A = combine(low, high, mask)
        fac, U = factor_solution(A, F)
        E = P0 @ U - target
        values, vecs = np.linalg.eigh(gram(E))
        if values[0] <= 0 or values[-1] / values[0] > 1e12:
            raise ArithmeticError("Unidentifiable training-response Gram")
        self.W = (vecs * (values**-0.5)) @ vecs.T
        E = E @ self.W
        inv = fac.solve(np.eye(len(mask)))
        D = high - low
        self.M = D @ inv
        V = P0 @ inv
        self.G = V.T @ V
        self.H = V.T @ E
        self.S = D @ (U @ self.W)
        self.J = gram(E)
        self.base_training = np.linalg.norm(P0 @ U - target, axis=0)
        self.add = np.flatnonzero(~mask)
        self.drop = np.flatnonzero(mask)
        self.calls = 0
        self.max_valid_condition = 0.0

    def row_proposals(self, indices, sign, ids):
        d = 1 + sign * self.M[indices, indices]
        usable = np.abs(d) > 1e-10
        indices, d = indices[usable], d[usable]
        delta = sign * self.S[indices] / d[:, None]
        diag = -2 * self.H[indices] * delta + self.G[indices, indices, None] * delta**2
        trace = diag.sum(axis=1)
        first = np.lexsort((ids[indices], trace))
        sets = [indices[first[:96]]]
        for j in range(diag.shape[1]):
            rank = np.lexsort((ids[indices], diag[:, j]))
            sets.append(indices[rank[:12]])
        members = set(map(int, np.concatenate(sets)))
        pool = [int(i) for i in indices[first] if int(i) in members]
        return np.array(pool), indices[first]

    def evaluate(self, packed):
        """Return exact small-system spectrum scores; invalid systems have inf."""
        packed = np.asarray(packed, dtype=np.intp)
        n, k = packed.shape
        self.calls += n
        if n == 0:
            return np.empty((0, 2))
        sign = np.repeat([1.0, -1.0], k // 2)
        M = self.M[packed[:, :, None], packed[:, None, :]]
        B = np.eye(k)[None] + sign[None, :, None] * M
        s = np.linalg.svd(B, compute_uv=False)
        good = (s[:, -1] > 0) & (s[:, 0] <= 1e8 * s[:, -1])
        out = np.full((n, 2), np.inf)
        if not np.any(good):
            return out
        self.max_valid_condition = max(
            self.max_valid_condition, float(np.max(s[good, 0] / s[good, -1]))
        )
        J = packed[good]
        X = np.linalg.solve(B[good], sign[None, :, None] * self.S[J])
        Xt = X.transpose(0, 2, 1)
        H = self.H[J]
        G = self.G[J[:, :, None], J[:, None, :]]
        C = H.transpose(0, 2, 1) @ X
        T = self.J - C - C.transpose(0, 2, 1) + Xt @ G @ X
        eigen = np.linalg.eigvalsh((T + T.transpose(0, 2, 1)) / 2)
        out[good] = np.column_stack((eigen[:, -1], eigen.sum(axis=1)))
        return out


def pick_candidates(screen, ids, rng):
    adds, rank_a = screen.row_proposals(screen.add, 1.0, ids)
    drops, rank_d = screen.row_proposals(screen.drop, -1.0, ids)
    results = []
    observations = {}
    for k in BLOCKS:

        def packet(a, b):
            return tuple(sorted(a)) + tuple(sorted(b))

        generated = {packet(rank_a[:k], rank_d[:k])}
        for p in (24, 72, 256):
            A, B = adds[:p], drops[:p]
            for _ in range(256):
                generated.add(
                    packet(rng.choice(A, k, replace=False), rng.choice(B, k, replace=False))
                )
        packets = np.asarray(sorted(generated), dtype=np.intp)
        vals = np.vstack([screen.evaluate(t) for t in np.array_split(packets, 12)])
        order = np.lexsort((vals[:, 1], vals[:, 0]))
        starts = [int(order[0]), int(order[min(1, len(order) - 1)])]
        best = []
        for row in starts:
            selected = packets[row].copy()
            value = tuple(vals[row])
            for _ in range(20):
                one = []
                for offset, pool in ((0, adds[:96]), (k, drops[:96])):
                    group = selected[offset : offset + k]
                    poss = np.setdiff1d(pool, group)
                    for j in range(k):
                        for x in poss:
                            t = selected.copy()
                            t[offset + j] = x
                            one.append(packet(t[:k], t[k:]))
                trials = np.asarray(sorted(set(one)), dtype=np.intp)
                if not len(trials):
                    break
                scored = np.vstack(
                    [
                        screen.evaluate(t)
                        for t in np.array_split(trials, max(1, (len(trials) + 159) // 160))
                    ]
                )
                top = int(np.lexsort((scored[:, 1], scored[:, 0]))[0])
                update = tuple(scored[top])
                if update >= value or value[0] - update[0] < 1e-8:
                    break
                selected = trials[top]
                value = update
            best.append((value, selected))
        value, winner = min(best, key=lambda x: x[0])
        observations[k] = {
            "lambda_max": float(value[0]),
            "trace": float(value[1]),
            "seed_packets": len(generated),
        }
        results.append((value, winner))
    value, chosen = min(results, key=lambda a: a[0])
    return value, chosen, observations


def fit(low, high, P0, F, target, ids, mask, rng):
    start = time.perf_counter()
    sc = Screen(low, high, mask, P0, F, target)
    (lam, trace), chosen, detail = pick_candidates(sc, ids, rng)
    k = len(chosen) // 2
    candidate = mask.copy()
    candidate[chosen[:k]] = True
    candidate[chosen[k:]] = False
    if candidate.sum() != K or np.count_nonzero(candidate != mask) != 2 * k:
        raise ValueError("Budget or block identity changed")
    A = combine(low, high, candidate)
    _, U = factor_solution(A, F)
    E = P0 @ U - target
    direct = np.linalg.eigvalsh(gram(E @ sc.W))
    if abs(direct[-1] - lam) > 1e-8:
        raise ArithmeticError("Direct refactor did not reproduce the prescribed screen")
    row = {
        "rank_bound": 2 * k,
        "rank_patterns": detail,
        "calls": sc.calls,
        "screen_valid_condition_max": sc.max_valid_condition,
        "ids_add": ids[chosen[:k]].tolist(),
        "ids_drop": ids[chosen[k:]].tolist(),
        "screen_max_squared_ratio": float(lam),
        "direct_spectrum": direct.tolist(),
        "screen_trace": float(trace),
        "strict_train_gate": bool(direct[-1] < CAP),
        "train_before": sc.base_training.tolist(),
        "train_after": np.linalg.norm(E, axis=0).tolist(),
        "wall_seconds": time.perf_counter() - start,
    }
    return candidate, row
