import numpy as np
from scipy import sparse

from meshless_cloud.operators.rbffd_nd import compute_weights


def require(value, message):
    if not value:
        raise ValueError(message)


def reproduce(points, centers, indices, M, rows, degree, kind):
    powers = [(a, t - a) for t in range(degree + 1) for a in range(t + 1)]
    values = []
    rank_min = 1.0
    for x, idx, row in zip(centers, indices, rows):
        off = points[idx, :2] - x[:2]
        scale = float(np.max(np.linalg.norm(off, axis=1)))
        require(np.isfinite(scale) and scale > 0, "support scale")
        v = off / scale
        V = np.column_stack([v[:, 0] ** a * v[:, 1] ** b for a, b in powers])
        sv = np.linalg.svd(V, compute_uv=False)
        require(
            np.isfinite(sv).all()
            and np.count_nonzero(sv > sv[0] * max(V.shape) * np.finfo(float).eps) == len(powers),
            "rank failure",
        )
        rank_min = min(rank_min, float(sv[-1] / sv[0]))
        w = M[int(row), idx].toarray().ravel()
        target = np.zeros(len(powers))
        if kind == "identity":
            target[0] = 1.0
        else:
            w = w * scale**2
            for k, p in enumerate(powers):
                if p in ((2, 0), (0, 2)):
                    target[k] = -2.0
        values.append(float(np.max(np.abs(V.T @ w - target))))
    out = np.asarray(values)
    require(np.isfinite(out).all() and np.max(out) <= 1e-10, "reproduction failure")
    return out, rank_min


def query_matrix(cloud, query, graph, degree, support):
    rows = np.repeat(np.arange(len(query.xyz)), support)
    data = []
    for point, indices in zip(query.xyz, graph.support_indices, strict=True):
        result = compute_weights(point, cloud.xyz[indices, :2], ("identity",), degree=degree)[
            "identity"
        ]
        require(
            np.isfinite(result.reproduction_residual) and result.reproduction_residual <= 1e-10,
            "query reproduction",
        )
        data.extend(result.weights)
    return sparse.csr_matrix(
        (data, (rows, graph.support_indices.ravel())), shape=(len(query.xyz), len(cloud.ids))
    )
