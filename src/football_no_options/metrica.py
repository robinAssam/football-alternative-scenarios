"""Real passes from Metrica's sample matches, for tuning and testing the pass model.

A failed pass is recorded only up to where it was cut out, not where it was
aimed. Scoring it at that point would give the answer away, because a defender
is standing there. So every pass, completed or not, is aimed at the teammate it
was most likely meant for, chosen without looking at whether it arrived.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from pitch_control.config import PitchControlConfig
from pitch_control.loaders import load_match
from pitch_control.velocities import add_velocities

from .pass_model import DEFAULT, PassConfig, blockage, lane_gaps, pass_chance, players

FOLDER = Path("data/raw/metrica")
IN_THE_AIR = "HEAD|CLEARANCE|CROSS|GOAL KICK|DEEP BALL"  # the model is for passes along the ground
MIN_LENGTH = 3.0  # metres; the direction of a shorter pass is too uncertain
DISTANCE_WEIGHT = 0.005  # radians per metre: prefer the nearer of two teammates in line


def load(game: int, folder: Path = FOLDER):
    """A match, and its tracking table with velocities."""
    match = load_match(game, folder)
    return match, add_velocities(match.tracking, match.fps)


def choose_passes(events: pd.DataFrame, tracking: pd.DataFrame) -> pd.DataFrame:
    """Completed and intercepted ground passes, with a `completed` column."""
    subtype = events.subtype.fillna("")
    completed = events.type == "PASS"
    cut_out = (events.type == "BALL LOST") & subtype.str.contains("INTERCEPTION")
    chosen = events[(completed | cut_out) & ~subtype.str.contains(IN_THE_AIR)].copy()
    chosen["completed"] = chosen.type == "PASS"
    length = np.hypot(chosen.end_x - chosen.start_x, chosen.end_y - chosen.start_y)
    tracked = tracking.loc[chosen.start_frame, "ball_x"].notna().to_numpy()
    return chosen[(length >= MIN_LENGTH) & tracked]


def intended_receiver(
    row: pd.Series, passer: str, start: np.ndarray, end: np.ndarray, ball_speed: float
) -> tuple[str, np.ndarray]:
    """The teammate closest to the pass's direction, and where the ball would meet them."""
    names, positions, velocities = players(row, passer.split("_")[0])
    keep = [i for i, name in enumerate(names) if name != passer]
    names, positions, velocities = [names[i] for i in keep], positions[keep], velocities[keep]
    seconds = np.linalg.norm(positions - start, axis=1) / ball_speed
    meeting = positions + velocities * seconds[:, None]
    offset = meeting - start
    distance = np.linalg.norm(offset, axis=1)
    direction = (end - start) / np.linalg.norm(end - start)
    angle = np.arccos(np.clip(offset @ direction / np.maximum(distance, 0.1), -1, 1))
    best = int(np.argmin(angle + DISTANCE_WEIGHT * distance))
    return names[best], meeting[best]


def aim_passes(passes: pd.DataFrame, tracking: pd.DataFrame, config: PitchControlConfig) -> pd.DataFrame:
    """Add `receiver`, `target_x` and `target_y`: who each pass was meant for."""
    aimed = [
        intended_receiver(
            tracking.loc[p["start_frame"]],
            f"{p['team']}_{p['from']}",
            np.array([p["start_x"], p["start_y"]]),
            np.array([p["end_x"], p["end_y"]]),
            config.ball_speed,
        )
        for p in passes.to_dict("records")
    ]
    return passes.assign(
        receiver=[name for name, _ in aimed],
        target_x=[point[0] for _, point in aimed],
        target_y=[point[1] for _, point in aimed],
    )


def pass_table(game: int, config: PassConfig = DEFAULT, folder: Path = FOLDER) -> pd.DataFrame:
    """Every chosen pass of a match, with the model's inputs and its chance."""
    match, tracking = load(game, folder)
    passes = aim_passes(choose_passes(match.events, tracking), tracking, config.control)
    goalkeepers = {team: match.goalkeeper(team) for team in ("Home", "Away")}
    results = [
        pass_chance(
            tracking,
            p["start_frame"],
            f"{p['team']}_{p['from']}",
            (p["target_x"], p["target_y"]),
            goalkeepers,
            config,
        )
        for p in passes.to_dict("records")
    ]
    return passes.assign(
        control=[r.control for r in results],
        lane_gap=[np.inf if r.lane_gap is None else r.lane_gap for r in results],
        chance=[r.chance for r in results],
        gaps=_all_gaps(passes, tracking, config),
    )


def _all_gaps(passes: pd.DataFrame, tracking: pd.DataFrame, config: PassConfig) -> list[np.ndarray]:
    """Each pass's gap to every defender, so other lane widths can be tried without a rerun."""
    gaps = []
    for p in passes.to_dict("records"):
        row = tracking.loc[p["start_frame"]]
        _, positions, velocities = players(row, "Away" if p["team"] == "Home" else "Home")
        ball = row[["ball_x", "ball_y"]].to_numpy(dtype=float)
        gaps.append(lane_gaps(ball, np.array([p["target_x"], p["target_y"]]), positions, velocities, config))
    return gaps


def blockages(passes: pd.DataFrame, width: float) -> np.ndarray:
    return np.array([blockage(gaps, width) for gaps in passes.gaps])
