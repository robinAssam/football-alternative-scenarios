"""Convert SoccerTrack v2 labels to the shared match format.

What differs between the dataset and our format:

* Labels have y pointing towards the camera; ours points away from it.
* The provider's event export has its axes swapped: its `x` runs across the
  pitch and its `y` along it, both from 0 to 1. Each event is seen from the
  acting team's side, as if that team attacked towards +x. Its clock is 1.04 s
  ahead of the video in match 117093.
* We name the team defending the left goal Home, so Home always attacks towards
  +x and nothing needs rotating.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import CREDIT, FPS, video_frame
from .schema import EVENT_COLUMNS, TRACKING_COLUMNS, Clip, ClipInfo

LENGTH, WIDTH = 105.0, 68.0
PERIODS = {1: "FIRST_HALF", 2: "SECOND_HALF"}


def build_clip(records: list[dict], ball_file, passes: pd.DataFrame, match_id, half, first, last) -> Clip:
    """The clip covering video frames `first` to `last`, with labels as positions."""
    players = player_table(records)
    home_side = left_goal_team(players)
    teams = {home_side: "Home", "right" if home_side == "left" else "left": "Away"}
    players["team"] = players["side"].map(teams)
    players["track_id"] = players["team"].str[0] + players["shirt"]
    names = players.drop_duplicates("player_id").set_index("player_id")[["track_id", "team"]]

    ball = ball_table(ball_file, first, last)
    tracking = pd.concat([players, ball], ignore_index=True)
    tracking["frame"] = tracking["video_frame"] - first
    tracking["time_s"] = tracking["frame"] / FPS
    tracking["confidence"] = np.nan
    tracking = tracking.sort_values(["frame", "role", "track_id"], ignore_index=True)

    info = ClipInfo(
        match_id=match_id,
        half=half,
        start_time_s=(first - 1) / FPS,
        fps=FPS,
        pitch_length=LENGTH,
        pitch_width=WIDTH,
        home_side=home_side,
        credit=CREDIT,
    )
    return Clip(info, tracking[TRACKING_COLUMNS], event_table(passes, names, first, last))


def player_table(records: list[dict]) -> pd.DataFrame:
    """One row per player and frame, in our coordinates."""
    rows = []
    for r in records:
        attributes, spot = r["attributes"], r["bbox_pitch"]
        rows.append(
            {
                "video_frame": video_frame(r),
                "player_id": str(attributes["player_id"]),
                "shirt": str(attributes["jersey"]),
                "side": attributes["team"],
                "role": attributes["role"],
                "x": round(spot["x_bottom_middle"], 2),
                "y": round(-spot["y_bottom_middle"], 2),
                "source": "label",
            }
        )
    return pd.DataFrame(rows)


def left_goal_team(players: pd.DataFrame) -> str:
    """The side, 'left' or 'right', whose goalkeeper is nearer the left goal."""
    keepers = players[players["role"] == "goalkeeper"]
    return keepers.groupby("side")["x"].mean().idxmin()


def ball_table(ball_file, first: int, last: int) -> pd.DataFrame:
    """The ball. The dataset draws straight lines between events, hence 'interpolated'."""
    with np.load(ball_file) as ball:
        table = pd.DataFrame({"video_frame": ball["frame"], "x": ball["x"], "y": -ball["y"]})
    table = table[table["video_frame"].between(first, last)].dropna()
    table[["x", "y"]] = table[["x", "y"]].astype(float).round(2)
    return table.assign(track_id="ball", team="", role="ball", source="interpolated")


# ---------------------------------------------------------------------------
# Passes
# ---------------------------------------------------------------------------


def load_passes(events_file, actions_file, half: int) -> pd.DataFrame:
    """Every pass and cross of a half, with frames of the video.

    `end_x` and `end_y` are in metres, with the passing team attacking towards +x.
    """
    events = pd.read_csv(events_file, encoding="utf-8")
    events = events[events["event_period"] == PERIODS[half]]
    events = events.assign(player_id=events["player_id"].map(_id), kinds=events["event_types"].fillna(""))
    offset = clock_offset(events, load_actions(actions_file, half))
    events["frame"] = ((events["event_time"] - offset) / 1000 * FPS).round().astype(int) + 1
    events = events.sort_values("frame", kind="stable", ignore_index=True)

    completed = events["kinds"].str.contains(r"\b(?:pass|cross)Succeeded\b")
    failed = events["kinds"].str.contains(r"\b(?:pass|cross)Failed\b")
    received = events["kinds"].str.contains(r"\b(?:pass|cross)Received\b")
    rows = []
    for index in events.index[completed | failed]:
        event = events.loc[index]
        later = events[events["frame"] > event["frame"]]
        receiver = _id(event["relative_player_id"]) if completed[index] else ""
        if receiver:
            later = later[(later["player_id"] == receiver) & received[later.index]]
        if later.empty:
            continue
        rows.append(
            {
                "start": event["frame"],
                "end": later["frame"].iloc[0],
                "passer": event["player_id"],
                "receiver": receiver,
                "end_x": event["relative_y"] * LENGTH - LENGTH / 2,
                "end_y": WIDTH / 2 - event["relative_x"] * WIDTH,
                "completed": bool(completed[index]),
            }
        )
    return pd.DataFrame(rows)


def load_actions(actions_file, half: int) -> pd.DataFrame:
    """The dataset's own ball actions for a half: `label`, `frame`, `position`, `player_id`."""
    actions = pd.DataFrame(json.loads(Path(actions_file).read_text(encoding="utf-8"))["actions"])
    actions = actions[actions["gameTime"].str.startswith(f"{half} -")].copy()
    actions["position"] = actions["position"].astype(int)
    actions["player_id"] = actions["player_id"].map(_id)
    return actions


def clock_offset(events: pd.DataFrame, actions: pd.DataFrame) -> int:
    """Milliseconds the provider's clock is ahead of the video.

    Both files describe the same passes, so the right offset is the one that
    lines up the most of them.
    """
    ours = events.loc[events["kinds"].str.contains("pass"), ["player_id", "event_time"]]
    theirs = actions.loc[actions["label"].isin(["PASS", "HIGH PASS"]), ["player_id", "position"]]
    pairs = ours.merge(theirs, on="player_id")
    gaps = pairs["event_time"] - pairs["position"]
    counts = gaps[gaps.abs() <= 5000].value_counts()
    if counts.empty or counts.iloc[0] < len(theirs) / 2:
        raise ValueError("The two event files do not line up")
    return int(counts.index[0])


def event_table(passes: pd.DataFrame, names: pd.DataFrame, first: int, last: int) -> pd.DataFrame:
    """`events.csv` for the passes that start and end inside the clip."""
    inside = passes[(passes["start"] >= first) & (passes["end"] <= last)]
    team = inside["passer"].map(names["team"])
    turn = team.map({"Home": 1, "Away": -1})  # Away attacks towards -x: rotate by 180 degrees
    table = pd.DataFrame(
        {
            "start_frame": inside["start"] - first,
            "end_frame": inside["end"] - first,
            "team": team,
            "from_id": inside["passer"].map(names["track_id"]),
            "to_id": inside["receiver"].map(names["track_id"]).fillna(""),
            "end_x": (inside["end_x"] * turn).round(2),
            "end_y": (inside["end_y"] * turn).round(2),
            "completed": inside["completed"],
        }
    )
    return table[EVENT_COLUMNS].reset_index(drop=True)


def _id(value) -> str:
    """Player ids as text: 467351, 467351.0 and '467351' are the same player."""
    return "" if pd.isna(value) else str(int(float(value)))
