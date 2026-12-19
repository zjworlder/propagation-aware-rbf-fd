"""Fixed unit-disk shifted-layer load family for prospective numerical comparison."""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Layer:
    cx: float
    cy: float
    major: float
    minor: float
    angle_degrees: float


TRAINING = (
    Layer(0.27, 0.21, 0.28, 0.16, 12.0),
    Layer(-0.35, 0.1, 0.27, 0.17, 61.0),
    Layer(-0.1, -0.32, 0.25, 0.15, 108.0),
    Layer(0.3, -0.22, 0.29, 0.18, 150.0),
    Layer(0.3930979670355178, 0.03871677043017644, 0.282, 0.156, 17),
    Layer(0.3457443398691868, 0.4212906970826917, 0.287, 0.163, 64),
    Layer(-0.038716770430176455, 0.3930979670355178, 0.292, 0.156, 111),
    Layer(-0.4212906970826917, 0.3457443398691868, 0.282, 0.163, 158),
    Layer(-0.3930979670355178, -0.038716770430176434, 0.287, 0.156, 25),
    Layer(-0.345744339869187, -0.4212906970826915, 0.292, 0.163, 72),
    Layer(0.03871677043017624, -0.3930979670355178, 0.282, 0.156, 119),
    Layer(0.4212906970826915, -0.34574433986918707, 0.287, 0.163, 166),
)
CONFIRMATION = (
    Layer(0.342936, 0.268294, 0.286, 0.153, 27.0),
    Layer(0.041973, 0.501842, 0.263, 0.171, 71.0),
    Layer(-0.29158, 0.356516, 0.299, 0.16, 117.0),
    Layer(-0.488177, 0.068276, 0.279, 0.172, 154.0),
    Layer(-0.327381, -0.323856, 0.266, 0.154, 199.0),
    Layer(-0.038442, -0.499903, 0.292, 0.167, 246.0),
    Layer(0.319228, -0.353473, 0.301, 0.151, 283.0),
    Layer(0.46773, -0.052923, 0.275, 0.174, 334.0),
)


def evaluate(points, role):
    """Return matrices of exact solution and forcing columns for the selected role."""
    family = {"training": TRAINING, "confirmation": CONFIRMATION}[role]
    xy = np.asarray(points, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] not in (2, 3) or not np.isfinite(xy).all():
        raise ValueError("Expected finite planar points")
    xy = xy[:, :2]
    r_squared = np.sum(xy**2, axis=1)
    if np.any(r_squared > 1 + 1e-12):
        raise ValueError("Point outside unit disk")
    bubble = 1 - r_squared
    solutions = []
    rhs = []
    for load in family:
        angle = math.radians(load.angle_degrees)
        c, s = math.cos(angle), math.sin(angle)
        rotation = np.array([[c, -s], [s, c]])
        shape = (rotation * np.array([load.major**-2, load.minor**-2])) @ rotation.T
        off = xy - [load.cx, load.cy]
        v = off @ shape
        g = np.exp(-np.sum(off * v, axis=1))
        u = bubble * g
        force = g * (
            4
            - 8 * np.sum(xy * v, axis=1)
            + 2 * bubble * np.trace(shape)
            - 4 * bubble * np.sum(v * v, axis=1)
        )
        solutions.append(u)
        rhs.append(force)
    return np.column_stack(solutions), np.column_stack(rhs)
