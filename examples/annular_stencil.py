"""Small meshless stencil demonstration. Run after installing the package."""

import numpy as np

from meshless_cloud.operators.rbffd_nd import compute_weights
from order_allocation.annulus import quadrature, visibility
from order_allocation.annulus.geometry import annulus_cloud


def main():
    cloud = annulus_cloud(nodes=160, seed=23)
    center = np.array([0.65, 0.06])
    xy = cloud.xyz[:, :2]
    visible = np.flatnonzero(visibility(np.tile(center, (len(xy), 1)), xy))
    distance = np.linalg.norm(xy[visible] - center, axis=1)
    support = xy[visible[np.argsort(distance)[:30]]]
    rows = compute_weights(center, support, ("dxx", "dyy"), degree=3)
    values = np.sum(support**2, axis=1)
    result = (rows["dxx"].weights + rows["dyy"].weights) @ values
    np.testing.assert_allclose(result, 4.0, atol=1.0e-10, rtol=0)
    points, w = quadrature(6)
    np.testing.assert_allclose(w.sum(), np.pi * (1 - 0.3**2))
    print("Polynomial Laplacian:", result, "annular area:", w.sum())


if __name__ == "__main__":
    main()
