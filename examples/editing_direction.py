"""Small common-direction and parent-relative acceptance demonstration."""

import numpy as np

from order_allocation.editing.controller import select_candidate
from order_allocation.editing.gradient import common_direction

G = np.ones((8, 3, 2))
G[:, :, 1] = 0.2
losses = np.ones(8)
rho = np.array([0.0, 0.1, 0.1])
status, direction = common_direction(G, losses, rho, lambda *_: None)
assert status["status"] == "COMMON_DIRECTION_AVAILABLE"
assert np.all(direction[0] == 0)
assert np.all(np.einsum("lnd,nd->l", G, direction) < 0)
assert select_candidate(losses, [(3, 0.99 * losses, 0, "move")]) == "move"
print("Common descent and acceptance checks passed.")
