"""Rank-four refinement from an equal-budget local-IMEX mask for a fixed parent.

The reference may be an operator, or a prescribed set of four calibration
fields at the nodes. Evaluation loads never enter the exchange ranking.
"""

import time

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from .exchange_screen import assess as default_assess


def optimize(
    low,
    high,
    reference,
    initial,
    projections,
    weights,
    training_rhs,
    ids,
    assess=default_assess,
    steps=6,
    *,
    reference_states=None,
):
    start = time.perf_counter()
    mask = initial.copy()
    count = int(mask.sum())
    by_id = {int(x): i for i, x in enumerate(ids)}
    if len(by_id) != len(ids) or mask.dtype != np.bool_ or not 0 < count < len(mask):
        raise ValueError("Invalid starting IDs or allocation")
    if not 0 <= steps <= 6 or training_rhs.shape != (len(ids), 4):
        raise ValueError("Invalid training scope")
    diff = (high - low).toarray()

    def direct(matrix):
        began = time.perf_counter()
        factor = splu(matrix.tocsc())
        state = factor.solve(training_rhs)
        actual = float(np.max(np.abs(matrix @ state - training_rhs)))
        if not np.isfinite(state).all() or actual > 1e-10:
            raise ArithmeticError("Training direct factor residual")
        return state, {
            "direct_wall": time.perf_counter() - began,
            "direct_raw_residual": actual,
            "factor_nnz": int(factor.L.nnz + factor.U.nnz),
        }

    if reference_states is None:
        reference_state, ref_cost = direct(reference)
    else:
        if reference is not None:
            raise ValueError("Choose either a reference operator or prescribed states")
        reference_state = np.asarray(reference_states, float)
        if reference_state.shape != training_rhs.shape or not np.isfinite(reference_state).all():
            raise ValueError("Reference fields must match the training RHS")
        ref_cost = {"source": "supplied nodal calibration fields"}

    def state_for(picked):
        flag = picked.astype(float)
        matrix = (sparse.diags(1 - flag) @ low + sparse.diags(flag) @ high).tocsr()
        state, cost = direct(matrix)
        return matrix, state, projections @ (state - reference_state), cost

    A, U, E, initial_cost = state_for(mask)
    original = U.copy()
    trace = []
    reason = "maximum six steps"
    for index in range(steps):
        record = assess(A, diff, projections, U, E, weights, mask, ids)
        best = record["best"]
        if best is None or best["worst_ratio_squared"] >= 1 - 1e-12:
            trace.append(dict(step=index + 1, census=record, accepted=False))
            reason = "no strict shortlisted compound step"
            break
        plus = [by_id[i] for i in best["add_ids"]]
        minus = [by_id[i] for i in best["remove_ids"]]
        if (
            len(set(plus)) != 2
            or len(set(minus)) != 2
            or np.any(mask[plus])
            or not np.all(mask[minus])
        ):
            raise ValueError("Invalid two-row exchange")
        take = mask.copy()
        take[plus] = True
        take[minus] = False
        if take.sum() != count:
            raise ValueError("Allocation budget changed")
        a, u, e, cost = state_for(take)
        G = E.T @ (weights[:, None] * E)
        lam, V = np.linalg.eigh((G + G.T) / 2)
        if lam[0] <= 0 or lam[-1] / lam[0] > 1e12:
            raise ValueError("Invalid baseline proxy Gram")
        whiten = (V * (lam**-0.5)) @ V.T
        z = e @ whiten
        H = z.T @ (weights[:, None] * z)
        spectrum = np.linalg.eigvalsh((H + H.T) / 2)
        if spectrum[-1] >= 1 - 1e-12 or abs(spectrum[-1] - best["worst_ratio_squared"]) > 1e-8:
            raise ArithmeticError("Trial does not reproduce the locked spectral gate")
        trace.append(
            dict(
                step=index + 1,
                census=record,
                accepted=True,
                direct_worst_spectrum=spectrum.tolist(),
                **cost,
            )
        )
        A, U, E, mask = a, u, e, take
    return {
        "mask": mask,
        "initial_training_state": original,
        "final_training_state": U,
        "trace": trace,
        "stop_reason": reason,
        "reference_cost": ref_cost,
        "initial_cost": initial_cost,
        "wall": time.perf_counter() - start,
    }
