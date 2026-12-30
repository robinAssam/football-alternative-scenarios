"""Make the table behind the safety score: python scripts/build_safety.py

Scores every usable pass of the three Metrica matches with the pass model and
keeps the percentiles. Needs the Metrica data (scripts/download_metrica.py).
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from football_no_options.metrica import pass_table
from football_no_options.safety import TABLE

GROUPS = [0, 20, 40, 60, 80, 100]


def main() -> None:
    with ProcessPoolExecutor(2) as pool:
        passes = pd.concat(pool.map(pass_table, [1, 2, 3]))
    table = np.percentile(passes.chance, range(101)).round(3)
    np.savetxt(TABLE, table, fmt="%.3f")
    print(f"{len(passes)} passes, {TABLE}")
    scores = np.searchsorted(table, passes.chance.round(3), side="right") - 1
    for low, high in zip(GROUPS, GROUPS[1:], strict=False):
        group = passes[(scores >= low) & (scores < high + (high == 100))]
        print(f"safety {low}-{high}: {len(group)} passes, {group.completed.mean():.0%} arrived")


if __name__ == "__main__":
    main()
