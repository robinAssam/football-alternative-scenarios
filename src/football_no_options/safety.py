"""How safe is a pass, next to the passes players really make?

Most passes arrive, so chances bunch together: 93% and 99% look alike, yet one is
lost seven times as often. The safety score spreads them out. It is the share of
real passes, in percent, that were no more likely to arrive. 50 is a typical pass.
"""

from functools import cache
from pathlib import Path

import numpy as np

TABLE = Path(__file__).with_name("safety.csv")


@cache
def percentiles() -> np.ndarray:
    """The chances that 0%, 1%, ... 100% of real passes stay under. From `scripts/build_safety.py`."""
    return np.loadtxt(TABLE)


def safety(chance: float) -> int:
    """From 1 (as risky as real passes get) to 99 (as safe as they get)."""
    below = np.searchsorted(percentiles(), round(chance, 3), side="right") - 1
    return int(np.clip(below, 1, 99))
