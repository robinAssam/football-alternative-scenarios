"""Fit the pass model's four numbers to Metrica Game 1: python scripts/tune_pass_model.py

Copy the printed line into `PassConfig`. The lane width is chosen by ten-fold
cross-validation: each tenth of the passes is predicted by a fit to the others.
"""

import numpy as np
from scipy.optimize import minimize

from football_no_options.metrica import blockages, pass_table
from football_no_options.pass_model import PassConfig, combine
from football_no_options.scoring import log_loss

WIDTHS = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
FOLDS = 10


def fit(control: np.ndarray, blocked: np.ndarray, completed: np.ndarray) -> PassConfig:
    def config(numbers) -> PassConfig:
        base, control_weight, lane_weight = numbers
        return PassConfig(base=base, control_weight=control_weight, lane_weight=lane_weight)

    def loss(numbers) -> float:
        return log_loss(combine(control, blocked, config(numbers)), completed)

    return config(minimize(loss, [1.0, 0.8, 0.5], method="Nelder-Mead").x)


def main() -> None:
    passes = pass_table(1)
    control, completed = passes.control.to_numpy(), passes.completed.to_numpy()
    fold = np.random.default_rng(1).permutation(len(passes)) % FOLDS
    print(f"{len(passes)} passes, {completed.mean():.1%} completed")

    held_out = {}
    for width in WIDTHS:
        blocked = blockages(passes, width)
        chance = np.empty(len(passes))
        for k in range(FOLDS):
            rest = fold != k
            config = fit(control[rest], blocked[rest], completed[rest])
            chance[~rest] = combine(control[~rest], blocked[~rest], config)
        held_out[width] = log_loss(chance, completed)
        print(f"lane width {width} m: held-out log loss {held_out[width]:.4f}")

    width = min(held_out, key=held_out.get)
    best = fit(control, blockages(passes, width), completed)
    print(
        f"base={best.base:.2f}, control_weight={best.control_weight:.2f}, "
        f"lane_weight={best.lane_weight:.2f}, lane_width={width}"
    )


if __name__ == "__main__":
    main()
