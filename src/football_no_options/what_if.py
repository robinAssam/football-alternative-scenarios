"""What if the pass had gone somewhere else?

Takes a paused frame, the player on the ball and a target, and gives the chance of
the pass arriving, what the pass is worth, and how sure we can be given how
accurate the positions are.

    value = chance x own threat there - (1 - chance) x the opponent's threat there

The pass that was really played is scored by the same model, never by its known
result: comparing an estimate with a result would be unfair to one of them.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pitch_control.config import PitchDimensions
from pitch_control.model import make_grid, pitch_control_at_frame
from scipy.signal import savgol_filter

from .metrica import intended_receiver
from .pass_model import DEFAULT, pass_chance
from .safety import safety
from .schema import BALL_ID, Clip
from .threat import threat

WINDOW = 51  # frames, 2 seconds: the best for the labels, and good for our tracking


@dataclass(frozen=True)
class Errors:
    """Typical errors left after smoothing, per axis."""

    position: float  # metres
    velocity: float  # metres per second


# From `scripts/tune_smoothing.py`: what rounding to SoccerTrack's grid leaves behind.
LABEL_ERRORS = Errors(0.15, 0.2)
# From `scripts/measure_tracking_error.py`: how much our tracking and the labels vary against each other.
TRACKING_ERRORS = Errors(0.6, 0.3)

REPEATS = 50
RANGE = (10, 90)  # percentiles: 8 of 10 repeats fall inside

SAFER = 10  # points of safety a pass must gain to be called safer (the page says so too, in frames.ts)
ON_THE_LINE = 1.0  # metres: with a defender this near the ball's path, the model is too kind


class WhatIfError(ValueError):
    """The question cannot be answered, with a reason that can be shown to the user."""


@dataclass(frozen=True)
class Estimate:
    frame: int
    target: tuple[float, float]
    receiver_id: str | None  # who it is aimed at, or else who would most likely win it
    offside: bool  # the player it is aimed at
    chance: float
    chance_low: float
    chance_high: float
    safety: int  # 1 to 99, compared with real passes
    safety_low: int
    safety_high: int
    value: float
    value_low: float
    value_high: float
    threat_id: str | None  # the defender nearest the ball's path
    threat_gap: float | None  # metres


def smooth(positions: np.ndarray, fps: float, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Positions and velocities from a parabola fitted around each frame. Frames run down the rows."""
    options = {"window_length": window, "polyorder": 2, "axis": 0}
    return savgol_filter(positions, **options), savgol_filter(positions, deriv=1, delta=1 / fps, **options)


def column(track_id: str) -> str:
    """'H7' -> 'Home_7', the name pitch_control uses."""
    return ("Home_" if track_id[0] == "H" else "Away_") + track_id[1:]


def track(name: str) -> str:
    """'Home_7' -> 'H7'."""
    return name[0] + name.split("_")[1]


class WhatIf:
    """Answers questions about one clip."""

    def __init__(self, clip: Clip):
        self.clip = clip
        self.table = wide_table(clip)
        self.errors = LABEL_ERRORS if clip.is_labels else TRACKING_ERRORS
        keepers = clip.tracking[clip.tracking.role == "goalkeeper"].drop_duplicates("team")
        self.goalkeepers = {team: i[1:] for team, i in zip(keepers.team, keepers.track_id, strict=True)}

    def ask(
        self,
        frame: int,
        passer_id: str,
        target: tuple[float, float] | None = None,
        receiver_id: str | None = None,
        moved: dict[str, tuple[float, float]] | None = None,
        repeats: int = REPEATS,
    ) -> Estimate:
        """Score a pass to a point, or to a teammate (then aimed where the ball would meet them).

        With no repeats it is much faster, and the ranges have no width.
        """
        table = self._frame(frame, moved)
        self._must_be_there(table, passer_id)
        if passer_id in (moved or {}):
            raise WhatIfError("The player on the ball cannot be moved.")
        if receiver_id is not None:
            if receiver_id == passer_id or receiver_id[0] != passer_id[0]:
                raise WhatIfError("Choose a teammate of the player on the ball.")
            self._must_be_there(table, receiver_id)
            target = meeting_point(table.iloc[0], receiver_id)
        if target is None:
            raise WhatIfError("Choose where the pass should go.")
        length, width = self.clip.info.pitch_length, self.clip.info.pitch_width
        if receiver_id is None and (abs(target[0]) > length / 2 or abs(target[1]) > width / 2):
            raise WhatIfError("Choose a spot on the pitch.")
        # A teammate running out of play is met on the line.
        target = (
            float(np.clip(target[0], -length / 2, length / 2)),
            float(np.clip(target[1], -width / 2, width / 2)),
        )
        return self._estimate(table, frame, passer_id, target, receiver_id, repeats)

    def real(self, index: int) -> Estimate:
        """Score a pass of the clip at the moment it was played, aimed at who it was meant for."""
        event = self.clip.events.iloc[index]
        frame = int(event.start_frame)
        receiver_id = event.to_id or None
        if receiver_id is None:
            row = self._frame(frame).iloc[0]
            start = row[["ball_x", "ball_y"]].to_numpy(dtype=float)
            end = np.array([event.end_x, event.end_y])
            name, _ = intended_receiver(row, column(event.from_id), start, end, DEFAULT.control.ball_speed)
            receiver_id = track(name)
        return self.ask(frame, event.from_id, receiver_id=receiver_id)

    def safer(self, index: int) -> Estimate | None:
        """The most valuable of the clearly safer passes to a teammate, instead of a pass of the clip."""
        event, real = self.clip.events.iloc[index], self.real(index)
        now = self.clip.tracking[self.clip.tracking.frame == real.frame]
        mates = now[(now.team == event.team) & (now.track_id != event.from_id)].track_id
        options = [self.ask(real.frame, event.from_id, receiver_id=mate, repeats=0) for mate in mates]
        safer = [
            option
            for option in options
            if option.safety >= real.safety + SAFER
            and not option.offside
            and (option.threat_gap is None or option.threat_gap >= ON_THE_LINE)
        ]
        if not safer:
            return None
        best = max(safer, key=lambda option: option.value)
        return self.ask(real.frame, event.from_id, receiver_id=best.receiver_id)

    def control(
        self, frame: int, team: str, moved: dict[str, tuple[float, float]] | None = None
    ) -> tuple[np.ndarray, list[str]]:
        """Home's chance of winning the ball if `team` plays it to each cell, and who is offside.

        The first row is the bottom. Players who are offside win nothing: they may not receive the ball.
        """
        size = PitchDimensions(self.clip.info.pitch_length, self.clip.info.pitch_width)
        surface = pitch_control_at_frame(
            self._frame(frame, moved), frame, team, self.goalkeepers, make_grid(size), DEFAULT.control
        )
        home = surface.attack if team == "Home" else surface.defence
        share = home / (surface.attack + surface.defence)  # the model stops at 99% shared out
        return share, [track(name) for name in surface.offside_players]

    def _frame(self, frame: int, moved: dict[str, tuple[float, float]] | None = None) -> pd.DataFrame:
        if frame not in self.table.index:
            raise WhatIfError(f"The clip has no frame {frame}.")
        table = self.table.loc[[frame]].copy()
        if table[["ball_x", "ball_y"]].isna().any(axis=None):
            raise WhatIfError("The ball's position is unknown here.")
        for track_id, (x, y) in (moved or {}).items():
            self._must_be_there(table, track_id)
            table[f"{column(track_id)}_x"], table[f"{column(track_id)}_y"] = float(x), float(y)
        return table

    @staticmethod
    def _must_be_there(table: pd.DataFrame, track_id: str) -> None:
        name = f"{column(track_id)}_x"
        if name not in table or table[name].isna().any():
            raise WhatIfError(f"Player {track_id} is not on the pitch here.")

    def _estimate(self, table, frame, passer_id, target, receiver_id, repeats) -> Estimate:
        def score(row: pd.DataFrame):
            result = pass_chance(row, frame, column(passer_id), target, self.goalkeepers)
            return result, result.chance * own - (1 - result.chance) * opponents

        size = self.clip.info.pitch_length, self.clip.info.pitch_width
        own, opponents = (threat(target, team, *size) for team in self._teams(passer_id))
        result, value = score(table)
        scores = [score(row) for row in shifted(table, self.errors, repeats)] or [(result, value)]
        chance_low, chance_high = np.percentile([r.chance for r, _ in scores], RANGE)
        value_low, value_high = np.percentile([v for _, v in scores], RANGE)
        return Estimate(
            frame=frame,
            target=target,
            receiver_id=receiver_id or (result.receiver and track(result.receiver)),
            offside=receiver_id is not None and column(receiver_id) in result.offside,
            chance=result.chance,
            chance_low=float(chance_low),
            chance_high=float(chance_high),
            safety=safety(result.chance),
            safety_low=safety(chance_low),
            safety_high=safety(chance_high),
            value=value,
            value_low=float(value_low),
            value_high=float(value_high),
            threat_id=result.lane_threat and track(result.lane_threat),
            threat_gap=result.lane_gap,
        )

    @staticmethod
    def _teams(passer_id: str) -> tuple[str, str]:
        return ("Home", "Away") if passer_id[0] == "H" else ("Away", "Home")


def wide_table(clip: Clip) -> pd.DataFrame:
    """One row per frame with positions and velocities, as pitch_control expects. Smoothed."""
    rows = clip.tracking[clip.tracking.role != "referee"]
    columns = {}
    for axis in ("x", "y"):
        wide = rows.pivot(index="frame", columns="track_id", values=axis)
        wide = wide.reindex(range(int(clip.tracking.frame.max()) + 1))
        for track_id, series in wide.items():
            if track_id == BALL_ID:
                columns[f"ball_{axis}"] = series  # made of straight lines already
                continue
            position, velocity = _smooth_runs(series, clip.info.fps)
            columns[f"{column(track_id)}_{axis}"] = position
            columns[f"{column(track_id)}_v{axis}"] = velocity
    return pd.DataFrame(columns)


def _smooth_runs(series: pd.Series, fps: float) -> tuple[pd.Series, pd.Series]:
    """Smooth each unbroken stretch. One shorter than the window keeps its positions and stands still."""
    position, velocity = series.copy(), series * 0.0
    present = series.notna()
    for _, run in series[present].groupby((~present).cumsum()[present]):
        if len(run) >= WINDOW:
            position[run.index], velocity[run.index] = smooth(run.to_numpy(), fps, WINDOW)
    return position, velocity


def meeting_point(row: pd.Series, receiver_id: str) -> tuple[float, float]:
    """Where a pass played now would meet a teammate who keeps running."""
    name = column(receiver_id)
    position = row[[f"{name}_x", f"{name}_y"]].to_numpy(dtype=float)
    velocity = row[[f"{name}_vx", f"{name}_vy"]].to_numpy(dtype=float)
    ball = row[["ball_x", "ball_y"]].to_numpy(dtype=float)
    x, y = position + velocity * np.linalg.norm(position - ball) / DEFAULT.control.ball_speed
    return float(x), float(y)


def shifted(table: pd.DataFrame, errors: Errors, repeats: int = REPEATS) -> list[pd.DataFrame]:
    """Copies of one frame with every position and velocity off by a typical error.

    The same shifts every time, so asking the same question twice gives the same answer.
    """
    error = np.array([errors.velocity if c.endswith(("_vx", "_vy")) else errors.position for c in table])
    shifts = np.random.default_rng(0).normal(size=(repeats, len(error))) * error
    return [table + shift for shift in shifts]
