"""Write the text inputs used by the independent annular assembly program.

After package installation, call export() on a frozen 1,504-node cloud.
The three modes of medusa_validation are radial, uniform-q8 and mask.
The last one checks the 626-row annular confirmation budget.
"""

from pathlib import Path

import numpy as np

from order_allocation.annulus.geometry import annulus_query_set


def export(folder, cloud, selected_ids=None):
    if len(cloud.ids) != 1504 or np.count_nonzero(cloud.kind) != 189:
        raise ValueError("Unexpected annular cloud")
    if selected_ids is not None:
        ids = np.asarray(selected_ids)
        if (
            ids.shape != (626,)
            or len(np.unique(ids)) != 626
            or not np.isin(ids, cloud.ids[cloud.kind == 0]).all()
        ):
            raise ValueError("Expected precisely 626 unique interior IDs")
    root = Path(folder)
    root.mkdir(exist_ok=False)
    with (root / "cloud.tsv").open("w") as stream:
        for i, pt, k in zip(cloud.ids, cloud.xyz, cloud.kind, strict=True):
            stream.write(f"{int(i)}\t{pt[0]:.17g}\t{pt[1]:.17g}\t{int(k)}\n")
    if selected_ids is not None:
        np.savetxt(root / "high-mask.tsv", ids, fmt="%d")
    for n in (43, 57, 79):
        q = annulus_query_set(f"Q{n}", "test", n)
        np.savetxt(
            root / f"Q{n}.tsv", np.column_stack((q.xyz, q.weights)), delimiter="\t", fmt="%.17g"
        )
