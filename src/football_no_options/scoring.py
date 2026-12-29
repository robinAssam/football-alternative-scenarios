"""Measures of how good predicted chances are."""

import numpy as np
import pandas as pd


def brier(chance, happened) -> float:
    """Mean squared difference between the chance and what happened. 0 is perfect; lower is better."""
    return float(np.mean((np.asarray(chance, dtype=float) - np.asarray(happened, dtype=float)) ** 2))


def log_loss(chance, happened) -> float:
    """Like the Brier score, but much harder on confident mistakes. Lower is better."""
    chance = np.clip(np.asarray(chance, dtype=float), 1e-6, 1 - 1e-6)
    return float(-np.mean(np.where(happened, np.log(chance), np.log(1 - chance))))


def calibration(chance, happened, groups: int = 6) -> pd.DataFrame:
    """Predicted against real rate, in equally sized groups from the lowest chance to the highest."""
    table = pd.DataFrame({"predicted": chance, "real": np.asarray(happened, dtype=float)})
    group = pd.qcut(table.predicted.rank(method="first"), groups, labels=False)
    result = table.groupby(group).mean()
    result["passes"] = table.groupby(group).size()
    # 95% Wilson interval, which stays sensible when every pass in a group arrived.
    z, n = 1.96, result.passes
    middle = (result.real + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(result.real * (1 - result.real) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return result.assign(low=middle - half, high=middle + half)


def gain_range(better, worse, happened, repeats: int = 2000) -> tuple[float, float]:
    """95% range for how much lower the first Brier score is, by resampling the passes."""
    happened = np.asarray(happened, dtype=float)
    gain = (np.asarray(worse) - happened) ** 2 - (np.asarray(better) - happened) ** 2
    pick = np.random.default_rng(0).integers(0, len(gain), (repeats, len(gain)))
    low, high = np.quantile(gain[pick].mean(axis=1), [0.025, 0.975])
    return float(low), float(high)
