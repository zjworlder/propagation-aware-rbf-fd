"""After 'python -m pip install .', run 'python examples/row_exchange.py'.

A 20-row algebra check of the response update, independent of study data.
"""

import numpy as np
from scipy.sparse import diags, eye

from order_allocation import combine, factor_solution, local_imex
from order_allocation.metrics import field_norms, sensitivity, worst_combination
from order_allocation.rank_kernel import Screen


def main():
    n = 20
    x = np.linspace(0.0, 1.0, n)
    low = diags([-np.ones(n - 1), 3 + x, -np.ones(n - 1)], [-1, 0, 1]).tocsr()
    proxy, high = low + diags(0.11 + 0.06 * x), low + diags(0.21 + 0.07 * x)
    f = np.column_stack([np.sin(4 * x), np.cos(7 * x), x * x])
    ids, weights = np.arange(n), np.ones(n)
    initial, _ = local_imex(low, proxy, f, ids, 8)
    _, target = factor_solution(proxy, f)
    screen = Screen(low, high, initial, eye(n, format="csr"), f, target)
    blocks = np.array([np.r_[screen.add[i : i + 2], screen.drop[i : i + 2]] for i in range(7)])
    scores = screen.evaluate(blocks)[:, 0]
    best = int(np.argmin(scores))
    trial = initial.copy()
    trial[blocks[best]] = ~trial[blocks[best]]
    assert trial.sum() == initial.sum() == 8
    _, old = factor_solution(combine(low, high, initial), f)
    _, new = factor_solution(combine(low, high, trial), f)
    base, edited = old - target, new - target
    result = worst_combination(edited, base, weights)
    np.testing.assert_allclose(scores[best], result["squared_ratio"], rtol=1.0e-10)
    changes = sensitivity(field_norms(edited, weights), field_norms(base, weights))
    print("High-order rows:", trial.sum(), "worst squared ratio:", scores[best])
    print("Mean reduction:", changes["reduction"], "wins:", changes["wins"])


if __name__ == "__main__":
    main()
