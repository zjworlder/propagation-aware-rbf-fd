"""Fixed-graph eight-load Poisson VJP adapter; no global PDE or adjoint solves."""

import math
import time

import numpy as np

from meshless_cloud.operators.rbffd_nd import compute_weights, weights_vjp

NLOAD = 8
MAX_PARITY = 2247
MAX_VJP = 17976


def require(value, message):
    if not value:
        raise ValueError(message)


def source_gradient(xy):
    xy = np.asarray(xy, dtype=float)
    require(xy.ndim == 2 and xy.shape[1] == 2 and np.isfinite(xy).all(), "source xy")
    r = np.linalg.norm(xy, axis=1)
    require(np.all(r > 0), "source radius")
    theta = np.arctan2(xy[:, 1], xy[:, 0])
    er = xy / r[:, None]
    et = np.column_stack((-er[:, 1], er[:, 0]))
    values = []
    for m in (2, 3, 4, 5):
        B = 4 - m * m + 1.3 * (m * m - 1) / r - 0.3 * m * m / r**2
        Bp = -1.3 * (m * m - 1) / r**2 + 0.6 * m * m / r**3
        for phase, dphase in (
            (np.cos(m * theta), -m * np.sin(m * theta)),
            (np.sin(m * theta), m * np.cos(m * theta)),
        ):
            values.append(
                Bp[:, None] * phase[:, None] * er + (B / r)[:, None] * dphase[:, None] * et
            )
    result = np.stack(values, axis=1)
    require(np.isfinite(result).all(), "nonfinite source gradient")
    return result


class CompactWork:
    """In-memory work counter for local stencil operations."""

    def __init__(self):
        self.counts = {
            "parity_attempted": 0,
            "parity_returned": 0,
            "vjp_attempted": 0,
            "vjp_returned": 0,
            "source_points_attempted": 0,
            "source_points_returned": 0,
        }
        self.times = {}

    def checkpoint(self, *args, **kwargs):
        pass

    def call(self, kind, phase, load, row, fn):
        self.counts[kind + "_attempted"] += 1
        result = fn()
        self.counts[kind + "_returned"] += 1
        return result


def coordinate_gradients(
    cloud, physical_graph, query_graph, U, E, W, Lambda, interior, A, P, work
):
    """Return per-load operator/query/source/total and parity; no global solves."""
    xy = np.asarray(cloud.xyz[:, :2])
    interior = np.asarray(interior, dtype=np.int64)
    U = np.asarray(U)
    E = np.asarray(E)
    W = np.asarray(W)
    Lambda = np.asarray(Lambda)
    n = len(xy)
    require(
        U.shape == (n, NLOAD)
        and E.shape == (len(W), NLOAD)
        and Lambda.shape == (len(interior), NLOAD),
        "gradient dimensions",
    )
    require(
        np.array_equal(physical_graph.center_ids, cloud.ids[interior])
        and np.array_equal(
            physical_graph.neighbor_ids, cloud.ids[physical_graph.neighbor_indices]
        ),
        "physical support binding",
    )
    require(
        np.array_equal(query_graph.support_ids, cloud.ids[query_graph.support_indices]),
        "query support binding",
    )
    for a in (U, E, W, Lambda):
        require(np.isfinite(a).all(), "nonfinite gradient input")
    maximum = 0.0
    where = None
    for k, i in enumerate(interior):
        ix = physical_graph.neighbor_indices[k]
        local = work.call(
            "parity",
            "physical-parity",
            None,
            k,
            lambda: compute_weights(xy[i], xy[ix], ("dxx", "dyy"), degree=6),
        )
        saved = A[i, ix].toarray().ravel()
        current = -(local["dxx"].weights + local["dyy"].weights)
        ratio = float(np.max(np.abs(current - saved)) / max(1.0, float(np.max(np.abs(saved)))))
        if ratio > maximum:
            maximum = ratio
            where = ["physical", int(k)]
        require(np.isfinite(ratio) and ratio <= 1e-10, "physical row parity " + str(k))
    for q in range(len(W)):
        ix = query_graph.support_indices[q]
        local = work.call(
            "parity",
            "query-parity",
            None,
            q,
            lambda: compute_weights(query_graph.query_xyz[q], xy[ix], ("identity",), degree=6),
        )
        saved = P[q, ix].toarray().ravel()
        ratio = float(
            np.max(np.abs(local["identity"].weights - saved))
            / max(1.0, float(np.max(np.abs(saved))))
        )
        if ratio > maximum:
            maximum = ratio
            where = ["query", int(q)]
        require(np.isfinite(ratio) and ratio <= 1e-10, "query row parity " + str(q))
    work.checkpoint("parity-complete", None, None, True)
    components = {k: np.zeros((NLOAD, n, 2), dtype=float) for k in ("operator", "query", "source")}
    start = time.perf_counter()
    cpu = time.process_time()
    work.counts["source_points_attempted"] += len(interior) * NLOAD
    g = source_gradient(xy[interior])
    work.counts["source_points_returned"] += len(interior) * NLOAD
    work.times["source-derivatives"] = {
        "wall_seconds": time.perf_counter() - start,
        "cpu_seconds": time.process_time() - cpu,
    }
    for l in range(NLOAD):
        components["source"][l, interior, :] = Lambda[:, l, None] * g[:, l, :]
        phase = "physical-vjp"

        try:
            for k, i in enumerate(interior):
                ix = physical_graph.neighbor_indices[k]
                b = Lambda[k, l] * U[ix, l]
                center, points = work.call(
                    "vjp",
                    phase,
                    l,
                    k,
                    lambda: weights_vjp(xy[i], xy[ix], {"dxx": b, "dyy": b}, degree=6),
                )
                components["operator"][l, i] += center
                np.add.at(components["operator"][l], ix, points)
            phase = "query-vjp"
            for q in range(len(W)):
                ix = query_graph.support_indices[q]
                b = 2.0 * W[q] * E[q, l] * U[ix, l]
                _, points = work.call(
                    "vjp",
                    phase,
                    l,
                    q,
                    lambda: weights_vjp(
                        query_graph.query_xyz[q], xy[ix], {"identity": b}, degree=6
                    ),
                )
                np.add.at(components["query"][l], ix, points)
            work.checkpoint("load-complete", l, None, True)
        except Exception:
            raise
    boundary = np.asarray(cloud.kind) != 0
    for a in components.values():
        a[:, boundary, :] = 0.0
    total = sum(components.values())
    require(np.isfinite(total).all(), "nonfinite total gradient")
    return {
        **components,
        "total": total,
        "parity_max": maximum,
        "parity_location": where,
        "counts": dict(work.counts),
        "timings": dict(work.times),
    }


def common_direction(G, Jcols, rho, record):
    """Exactly one SLSQP call; raw optimizer evidence retained without repair."""
    from scipy.optimize import minimize

    G = np.asarray(G, dtype=float)
    Jcols = np.asarray(Jcols, dtype=float)
    rho = np.asarray(rho, dtype=float)
    require(
        G.ndim == 3
        and G.shape[0] == 8
        and G.shape[2] == 2
        and Jcols.shape == (8,)
        and rho.shape == (G.shape[1],),
        "common-direction shape",
    )
    require(
        np.isfinite(G).all()
        and np.isfinite(Jcols).all()
        and np.all(Jcols > 0)
        and np.isfinite(rho).all()
        and np.all(rho >= 0),
        "common-direction finite/positive",
    )
    H = (G * rho[None, :, None] / Jcols[:, None, None]).reshape(8, -1)
    S = float(np.max(np.linalg.norm(H, axis=1)))
    require(np.isfinite(S) and S > 0, "zero gradient scale")
    B = H / S
    Q = B @ B.T
    require(np.isfinite(Q).all(), "nonfinite Q")
    record("qp-input", {"H": H, "Q": Q, "S": np.asarray(S), "alpha0": np.full(8, 1 / 8)})
    start = time.perf_counter()
    cpu = time.process_time()
    res = minimize(
        lambda a: 0.5 * float(a @ Q @ a),
        np.full(8, 1 / 8),
        jac=lambda a: Q @ a,
        bounds=[(0.0, 1.0)] * 8,
        constraints=(
            {"type": "eq", "fun": lambda a: float(np.sum(a) - 1.0), "jac": lambda a: np.ones(8)},
        ),
        method="SLSQP",
        options={"maxiter": 200, "ftol": 1e-12, "disp": False},
    )
    elapsed = time.perf_counter() - start
    cpu_elapsed = time.process_time() - cpu
    alpha = np.asarray(res.x, dtype=float)
    raw_fun = float(res.fun)
    record("qp-raw", {"alpha": alpha, "fun": np.asarray(raw_fun)})
    details = {
        "success": bool(res.success),
        "status": int(res.status),
        "message": str(res.message),
        "fun": raw_fun if math.isfinite(raw_fun) else None,
        "nit": int(res.nit),
        "nfev": int(res.nfev),
        "njev": int(res.njev),
        "wall_seconds": elapsed,
        "cpu_seconds": cpu_elapsed,
        "alpha": [float(x) if math.isfinite(float(x)) else None for x in alpha],
    }
    record("qp-output", details)
    tolerance = 64 * np.finfo(float).eps
    valid = bool(
        res.success
        and alpha.shape == (8,)
        and np.isfinite(alpha).all()
        and np.all(alpha >= -tolerance)
        and np.all(alpha <= 1 + tolerance)
        and abs(float(np.sum(alpha)) - 1.0) <= 1e-10
    )
    if not valid:
        return {"status": "QP_FAIL", "solver": details}, None
    v = (alpha @ B).reshape(G.shape[1], 2)
    vmax = float(np.max(np.linalg.norm(v, axis=1)))
    if not np.isfinite(vmax) or vmax <= 0:
        return {"status": "NO_FINITE_DIRECTION", "solver": details}, None
    d = -0.05 * rho[:, None] * v / vmax
    pred = -np.einsum("lnd,nd->l", G, d)
    resolved = bool(np.isfinite(pred).all() and np.all(pred > 1e-8 * Jcols))
    record(
        "qp-direction",
        {
            "alpha": alpha,
            "v": v,
            "direction": d,
            "predicted_decrease": pred,
            "row_scale": np.asarray(S),
        },
    )
    return {
        "status": "COMMON_DIRECTION_AVAILABLE" if resolved else "NO_RESOLVED_COMMON_DIRECTION",
        "solver": details,
        "predicted_decrease": pred.tolist(),
    }, d if resolved else None
