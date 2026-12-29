"""How likely is a pass to reach a teammate?

Two things decide it:

1. The target: would the passing team win the ball there? This is the pitch
   control of the spearman-pitch-control package.
2. The lane: how close is each defender to the ball on its way? Pitch control
   looks only at the target, so this part is new.

They are combined in a logistic formula, fitted to real passes:

    log-odds(chance) = base + control_weight x log-odds(control) - lane_weight x blockage

The tracking data has no ball height. The chance is therefore for a pass as real
players play it, which may be lifted over a defender. `lane_gap` says how close
the nearest defender is to the line, so a blocked lane is never hidden.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pitch_control.config import PitchControlConfig
from pitch_control.model import pitch_control_at_points

STEP = 0.5  # metres between the points checked along the lane


@dataclass(frozen=True)
class PassConfig:
    """The four fitted numbers come from `scripts/tune_pass_model.py` (Metrica Game 1)."""

    control: PitchControlConfig = PitchControlConfig()
    base: float = 1.41
    control_weight: float = 0.70
    lane_weight: float = 1.12
    lane_width: float = 2.0  # metres: how fast a defender's effect fades with distance from the ball
    # The lane leaves out both ends: a defender beside the passer is already behind the
    # ball when it leaves, and one beside the receiver is counted by pitch control.
    skip_start: float = 2.0
    skip_end: float = 3.0


DEFAULT = PassConfig()


@dataclass(frozen=True)
class PassChance:
    chance: float
    control: float  # the passing team's pitch control at the target
    receiver: str | None  # the teammate most likely to win the ball there
    lane_gap: float | None  # metres from the ball's path to the nearest defender
    lane_threat: str | None  # that defender
    offside: tuple[str, ...] = ()  # teammates who may not receive the pass


def players(row: pd.Series, team: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Names ('Home_7'), positions and velocities of a team's players in one frame."""
    names = [c[:-2] for c in row.index if c.startswith(f"{team}_") and c.endswith("_x")]
    names = [n for n in names if not np.isnan(row[f"{n}_x"])]
    positions = np.array([[row[f"{n}_x"], row[f"{n}_y"]] for n in names], dtype=float).reshape(-1, 2)
    velocities = np.array([[row[f"{n}_vx"], row[f"{n}_vy"]] for n in names], dtype=float).reshape(-1, 2)
    return names, positions, np.nan_to_num(velocities)


def lane_gaps(
    ball: np.ndarray, target: np.ndarray, positions: np.ndarray, velocities: np.ndarray, config: PassConfig
) -> np.ndarray:
    """How close the ball comes to each defender, in metres, if all keep their current velocity.

    Infinite for a pass too short to have a lane.
    """
    length = float(np.linalg.norm(target - ball))
    if length <= config.skip_start + config.skip_end:
        return np.full(len(positions), np.inf)
    along = np.arange(config.skip_start, length - config.skip_end + 1e-9, STEP)
    ball_path = ball + (along / length)[:, None] * (target - ball)
    seconds = along / config.control.ball_speed
    defenders = positions[None] + velocities[None] * seconds[:, None, None]  # (points, defenders, 2)
    return np.linalg.norm(defenders - ball_path[:, None], axis=2).min(axis=0)


def blockage(gaps: np.ndarray, width: float) -> float:
    """1 for a defender exactly in the ball's path, fading to 0 with distance; summed over defenders."""
    return float(np.exp(-0.5 * (gaps / width) ** 2).sum())


def log_odds(control):
    """Log-odds of the control, kept between 1% and 99% so that neither end is a certainty."""
    control = np.clip(control, 0.01, 0.99)
    return np.log(control / (1 - control))


def combine(control, blocked, config: PassConfig):
    """The chance from the two parts. Works on single numbers and on arrays."""
    score = config.base + config.control_weight * log_odds(control) - config.lane_weight * blocked
    return 1 / (1 + np.exp(-score))


def pass_chance(
    tracking: pd.DataFrame,
    frame: int,
    passer: str,
    target: tuple[float, float],
    goalkeepers: dict[str, str],
    config: PassConfig = DEFAULT,
) -> PassChance:
    """Chance that a pass from `passer` ('Home_7') to `target` reaches a teammate.

    `tracking` has one row per frame in metres with velocities, as made by
    `pitch_control.velocities.add_velocities`. Home attacks towards +x.
    """
    team = passer.split("_")[0]
    # Without the passer, who cannot receive their own pass.
    others = tracking.loc[[frame]].drop(columns=[c for c in tracking if c.rsplit("_", 1)[0] == passer])
    row = others.iloc[0]
    end = np.asarray(target, dtype=float)
    ball = row[["ball_x", "ball_y"]].to_numpy(dtype=float)
    if np.isnan(ball).any():
        raise ValueError(f"The ball's position is unknown in frame {frame}.")

    at_target = pitch_control_at_points(others, frame, team, goalkeepers, end[None], config.control)
    control = float(at_target.attack[0])
    receivers = [n for n in at_target.player_ids if n.startswith(f"{team}_")]  # listed first
    best = int(np.argmax(at_target.player_control[0, : len(receivers)])) if receivers else None

    defenders, positions, velocities = players(row, "Away" if team == "Home" else "Home")
    gaps = lane_gaps(ball, end, positions, velocities, config)
    nearest = int(np.argmin(gaps)) if len(gaps) and np.isfinite(gaps).any() else None
    return PassChance(
        chance=float(combine(control, blockage(gaps, config.lane_width), config)),
        control=control,
        receiver=None if best is None else receivers[best],
        lane_gap=None if nearest is None else float(gaps[nearest]),
        lane_threat=None if nearest is None else defenders[nearest],
        offside=tuple(at_target.offside_players),
    )
