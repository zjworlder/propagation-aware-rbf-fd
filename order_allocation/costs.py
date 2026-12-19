"""Process timing and paired request-cost diagnostics.

Cold intervals include process creation, output finalization and child exit.
The child must itself flush the required numerical outputs before it returns.
The caller provides one command as a sequence of arguments, never shell text.
"""

import math
import os
import subprocess
from time import perf_counter

import numpy as np


def measure_cold(argv, *, cwd=None):
    if not isinstance(argv, (list, tuple)) or not argv:
        raise ValueError("Provide a non-empty argument sequence")
    env = os.environ.copy()
    for key in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[key] = "1"
    start = perf_counter()
    result = subprocess.run(argv, cwd=cwd, env=env, check=False)
    elapsed = perf_counter() - start
    return dict(returncode=result.returncode, wall_seconds=elapsed)


def fit_requests(requests, wall):
    """Fit an intercept and marginal cost to post-warmup blocks."""
    x, y = np.asarray(requests, float), np.asarray(wall, float)
    if (
        x.ndim != 1
        or x.shape != y.shape
        or len(np.unique(x)) < 2
        or not np.isfinite([x, y]).all()
        or np.any(x <= 0)
        or np.any(y < 0)
    ):
        raise ValueError("Expected paired, finite timing blocks at distinct positive counts")
    intercept, slope = np.linalg.lstsq(np.column_stack([np.ones(len(x)), x]), y, rcond=None)[0]
    return float(intercept), float(slope)


def crossover(cold_a, cold_b, slope_a, slope_b, count=4):
    """First integer count at or above the measured block where A costs no more.

    This affine extrapolation is descriptive. None indicates no such point.
    """
    if (
        not np.isfinite([cold_a, cold_b, slope_a, slope_b]).all()
        or min(cold_a, cold_b, slope_a, slope_b) < 0
    ):
        raise ValueError("Expected finite nonnegative times and slopes")
    if cold_a <= cold_b:
        return count
    if slope_a >= slope_b:
        return None
    return count + math.ceil((cold_a - cold_b) / (slope_b - slope_a))
