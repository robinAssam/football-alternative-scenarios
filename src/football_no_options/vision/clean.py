"""From tracks to the shared format, with corrections made by hand kept apart."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..schema import BALL_ID, TRACKING_COLUMNS
from .camera import Camera

FILL = 12  # frames (0.5 s): longer gaps stay empty
STEADY = 9  # frames: feet are placed by the middle of this many boxes, so a bad box does not show


@dataclass(frozen=True)
class Corrections:
    """Contents of a `corrections.yaml`. Every entry is a decision made by looking at the video."""

    names: dict[str, str] = field(default_factory=dict)  # automatic id: shirt id, e.g. H3: H36
    drop: list[str] = field(default_factory=list)  # automatic ids that are not people in the match
    moves: list[dict] = field(default_factory=list)  # {id, first, last, to}: these frames are someone else
    ball: dict[int, list[float]] = field(default_factory=dict)  # frame: the spot on the ground, in pixels
    ball_drop: list[list[int]] = field(default_factory=list)  # [first, last]: wrong ball in these frames
    ball_lines: list[list[int]] = field(default_factory=list)  # [first, last]: replace detections by a line

    @classmethod
    def load(cls, path: Path) -> "Corrections":
        import yaml

        return cls(**(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}))


def automatic_ids(people: pd.DataFrame) -> dict[int, str]:
    """Ids without knowing shirt numbers: H1, H2, ... in order of appearance. Referees get R1, R2, ..."""
    first = people.drop_duplicates("track").sort_values(["frame", "track"])
    counts, ids = {}, {}
    for row in first.itertuples():
        letter = row.team[:1] or "R"
        counts[letter] = counts.get(letter, 0) + 1
        ids[row.track] = f"{letter}{counts[letter]}"
    return ids


def person_rows(people: pd.DataFrame) -> pd.DataFrame:
    """`track_id`, `team`, `role`, `x`, `y`, `source` and `confidence` for each detected person."""
    table = people.assign(track_id=people.track.map(automatic_ids(people)), source="detected")
    return table[["frame", "track_id", "team", "role", "x", "y", "source", "confidence"]]


def ball_rows(ball: pd.DataFrame) -> pd.DataFrame:
    return ball.assign(track_id=BALL_ID, team="", role="ball", source="detected")[
        ["frame", "track_id", "team", "role", "x", "y", "source", "confidence"]
    ]


def correct(rows: pd.DataFrame, corrections: Corrections, camera: Camera | None = None) -> pd.DataFrame:
    """Apply the corrections. Names of ids that do not exist are an error, so a typo cannot pass."""
    known = set(rows.track_id)
    used = {*corrections.names, *corrections.drop, *(m["id"] for m in corrections.moves)}
    if used - known:
        raise ValueError(f"corrections name ids that are not in the tracks: {sorted(used - known)}")

    rows = rows.copy()
    original = rows.track_id.copy()
    rows["track_id"] = original.map(corrections.names).fillna(original)
    for move in corrections.moves:
        rows.loc[(original == move["id"]) & rows.frame.between(move["first"], move["last"]), "track_id"] = (
            move["to"]
        )
    rows = rows[~(original.isin(corrections.drop) & (rows.track_id == original))]
    for first, last in corrections.ball_drop:
        rows = rows[~((rows.track_id == BALL_ID) & rows.frame.between(first, last))]
    for first, last in corrections.ball_lines:
        rows = rows[~((rows.track_id == BALL_ID) & rows.frame.between(first + 1, last - 1))]
    if corrections.ball:
        frames = list(corrections.ball)
        x, y = camera.to_pitch(np.array([corrections.ball[f] for f in frames], dtype=float)).T
        placed = pd.DataFrame(
            {"frame": frames, "track_id": BALL_ID, "team": "", "role": "ball", "x": x, "y": y}
        )
        rows = rows[~((rows.track_id == BALL_ID) & rows.frame.isin(frames))]
        rows = pd.concat([rows, placed.assign(source="manual", confidence=np.nan)], ignore_index=True)
    if corrections.ball_lines:
        rows = pd.concat(
            [rows, _lines(rows[rows.track_id == BALL_ID], corrections.ball_lines)], ignore_index=True
        )
    # Someone who took over another track also takes the right team and role.
    team = rows.track_id.str[0].map({"H": "Home", "A": "Away"}).fillna("")
    rows["team"] = team.where(rows.track_id != BALL_ID, "")
    main_role = rows.groupby("track_id").role.agg(lambda r: r.mode().iloc[0])
    rows["role"] = rows.track_id.map(main_role)
    return rows


def _lines(ball: pd.DataFrame, lines: list[list[int]]) -> pd.DataFrame:
    """The ball in the empty frames of each stretch, on straight lines between the frames that are known."""
    ball = ball.set_index("frame").sort_index()
    parts = []
    for first, last in lines:
        if first not in ball.index or last not in ball.index:
            raise ValueError(f"the ball is unknown at the start or end of the line {first} to {last}")
        empty = [f for f in range(first, last) if f not in ball.index]
        at = {axis: np.interp(empty, ball.index, ball[axis]) for axis in ("x", "y")}
        parts.append(pd.DataFrame({"frame": empty, **at}))
    ids = {"track_id": BALL_ID, "team": "", "role": "ball", "source": "interpolated", "confidence": np.nan}
    return pd.concat(parts).assign(**ids)


def tidy(
    rows: pd.DataFrame, fps: float, frames: int, fill: int = FILL, ball_fill: int = FILL
) -> pd.DataFrame:
    """The shared format: steadier positions, with short gaps filled in and marked `interpolated`."""
    parts = []
    for track_id, own in rows.groupby("track_id"):
        # Two boxes for one person after joining: keep the surer one.
        own = own.sort_values("confidence", ascending=False, na_position="first").drop_duplicates("frame")
        own = own.set_index("frame").sort_index()
        is_ball = track_id == BALL_ID
        whole = own.reindex(range(int(own.index.min()), int(own.index.max()) + 1))
        for axis in ("x", "y"):
            if not is_ball:
                steady = own[axis].rolling(STEADY, center=True, min_periods=1).median()
                whole[axis] = steady.rolling(STEADY, center=True, min_periods=1).mean().reindex(whole.index)
            whole[axis] = whole[axis].interpolate()
        gap = whole.source.isna()
        length = gap.groupby((~gap).cumsum()).transform("sum")
        whole = whole[~gap | (length <= (ball_fill if is_ball else fill))]
        whole["source"] = whole.source.fillna("interpolated")
        whole[["team", "role"]] = own[["team", "role"]].iloc[0].tolist()
        parts.append(whole.assign(track_id=track_id).rename_axis("frame").reset_index())
    table = pd.concat(parts, ignore_index=True)
    table = table[table.frame.between(0, frames - 1)]
    table["time_s"] = table.frame / fps
    table[["x", "y"]] = table[["x", "y"]].astype(float).round(2)
    return table.sort_values(["frame", "role", "track_id"], ignore_index=True)[TRACKING_COLUMNS]
