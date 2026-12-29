"""Expected threat (xT): how likely a team is to score soon with the ball in each part of the pitch.

    threat(zone) = P(shoot) x P(goal) + P(move the ball) x average threat of where it ends up

A move that fails is worth 0. The grid in `threat.csv` is made by
`scripts/build_threat.py` from StatsBomb open data. Method: Karun Singh,
https://karun.in/blog/expected-threat.html
"""

from functools import cache
from pathlib import Path

import numpy as np

GRID_FILE = Path(__file__).with_name("threat.csv")
COLUMNS, ROWS = 16, 12  # along the pitch towards the goal attacked, and across it


def solve(shots, goals, moves, arrivals, rounds: int = 200) -> np.ndarray:
    """Threat per zone from counts per zone. `arrivals[a, b]` counts completed moves from a to b."""
    actions = np.maximum(shots + moves, 1)
    shoot = shots / actions
    score = goals / np.maximum(shots, 1)
    move = arrivals / np.maximum(moves, 1)[:, None] * (moves / actions)[:, None]
    threat = np.zeros(len(shots))
    for _ in range(rounds):
        threat = shoot * score + move @ threat
    return threat


@cache
def grid() -> np.ndarray:
    """(rows, columns), for a team attacking towards the last column."""
    return np.loadtxt(GRID_FILE, delimiter=",")


def threat(point, team: str, length: float, width: float) -> float:
    """Threat of `team` having the ball at a point in metres. Home attacks towards +x.

    Blended between zone centres, so a small step never jumps a whole zone.
    """
    x, y = np.asarray(point, dtype=float) * (1 if team == "Home" else -1)
    values = grid()
    rows, columns = values.shape
    column = np.clip((x / length + 0.5) * columns - 0.5, 0, columns - 1)
    row = np.clip((y / width + 0.5) * rows - 0.5, 0, rows - 1)
    left, low = min(int(column), columns - 2), min(int(row), rows - 2)
    across, up = column - left, row - low
    lower = values[low, left] * (1 - across) + values[low, left + 1] * across
    upper = values[low + 1, left] * (1 - across) + values[low + 1, left + 1] * across
    return float(lower * (1 - up) + upper * up)
