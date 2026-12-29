"""Score the pass model on matches it was not tuned on: python scripts/evaluate_pass_model.py

Game 2 is the main test. Game 3 is a second one. Prints the scores
and saves the calibration chart.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np

from football_no_options.metrica import pass_table
from football_no_options.scoring import brier, calibration, gain_range, log_loss

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CHART = Path("docs/images/calibration.png")
AVERAGE_GAME_1 = 0.867  # completion rate in the tuning match
CLOSE = 1.0  # metres: a defender this near the line counts as on it
INK, MUTED, BLUE = "#1d2521", "#6b756f", "#2a78d6"


def report(game: int, passes) -> None:
    done = passes.completed.to_numpy()
    print(f"\nGame {game}: {len(passes)} passes, {done.mean():.1%} completed")
    print(f"{'':32s}Brier   log loss")
    average = np.full(len(passes), AVERAGE_GAME_1)
    for name, chance in [
        ("Always the average", average),
        ("Pitch control alone", passes.control),
        ("Pass model", passes.chance),
    ]:
        print(f"{name:32s}{brier(chance, done):.4f}  {log_loss(chance, done):.4f}")
    for name, other in [("the average", average), ("pitch control", passes.control)]:
        low, high = gain_range(passes.chance, other, done)
        print(f"Brier lower than {name} by (95% range): {low:.4f} to {high:.4f}")
    print(calibration(passes.chance, done).round(2).to_string(index=False))
    on_line = passes.lane_gap < CLOSE
    show_group("Defender within 1 m of the line", passes[on_line])
    show_group("  and the receiver is free (control over 95%)", passes[on_line & (passes.control > 0.95)])
    arrived = passes[passes.completed]
    right = arrived.team + "_" + arrived.to.astype(str) == arrived.receiver
    print(f"Receiver guessed correctly: {right.mean():.0%}")


def show_group(name: str, passes) -> None:
    real, model, control = passes.completed.mean(), passes.chance.mean(), passes.control.mean()
    print(f"{name}: {len(passes)} passes, {real:.0%} arrived; model {model:.0%}, pitch control {control:.0%}")


def draw(tables: dict) -> None:
    plt.rcParams.update({"font.family": "sans-serif", "text.color": INK, "axes.labelcolor": MUTED})
    figure, axes = plt.subplots(1, len(tables), figsize=(9, 4.6), sharey=True, layout="constrained")
    for axis, (game, passes) in zip(axes, tables.items(), strict=True):
        points = calibration(passes.chance, passes.completed)
        axis.plot([0, 1], [0, 1], color="#b9c0bc", linewidth=1, zorder=1)
        axis.vlines(points.predicted, points.low, points.high, color=BLUE, alpha=0.45, linewidth=2, zorder=2)
        axis.scatter(
            points.predicted, points.real, s=70, color=BLUE, edgecolor="white", linewidth=2, zorder=3
        )
        axis.set_title(f"Game {game}  ·  {len(passes)} passes", loc="left", fontsize=11, color=INK)
        axis.set_xticks(np.arange(0.4, 1.01, 0.1))
        axis.set(xlim=(0.3, 1.02), ylim=(0.3, 1.02), aspect="equal", xlabel="Chance the model gave")
        axis.xaxis.set_major_formatter("{x:.0%}")
        axis.yaxis.set_major_formatter("{x:.0%}")
        axis.grid(color="#e8ebe9", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(length=0, colors=MUTED)
        axis.spines[:].set_visible(False)
    axes[0].set_ylabel("Passes that arrived")
    axes[0].annotate("perfect", (0.42, 0.42), (0.45, 0.39), color=MUTED, fontsize=9)
    CHART.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(CHART, dpi=150, facecolor="white")
    print(f"\n{CHART}")


def main() -> None:
    games = [2, 3]
    with ProcessPoolExecutor(len(games)) as pool:
        tables = dict(zip(games, pool.map(pass_table, games), strict=True))
    for game, passes in tables.items():
        report(game, passes)
    draw(tables)


if __name__ == "__main__":
    main()
