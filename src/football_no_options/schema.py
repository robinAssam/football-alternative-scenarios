"""The shared match format: what every step reads and writes.

A clip is a folder with three files:

* `clip.json`: where the clip comes from, its frame rate and pitch size.
* `tracking.csv`: one row per person, or ball, per frame, in metres.
* `events.csv`: the passes in the clip.

Positions are in metres with the origin on the centre spot and +y upwards.
Home attacks towards +x. These are the coordinates of spearman-pitch-control.

Reading is strict about structure: a missing column or a word where a number
belongs raises `FormatError`. `validate` then checks the football: it returns
every problem it finds as a readable sentence, and an empty list if there are
none.
"""

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
import pandas as pd

TRACKING_COLUMNS = ["frame", "time_s", "track_id", "team", "role", "x", "y", "source", "confidence"]
EVENT_COLUMNS = ["start_frame", "end_frame", "team", "from_id", "to_id", "end_x", "end_y", "completed"]

TEAMS = ("Home", "Away")
TEAM_ROLES = ("player", "goalkeeper")
ROLES = (*TEAM_ROLES, "referee", "ball")
SOURCES = ("detected", "interpolated", "manual", "label")  # label: from a dataset
BALL_ID = "ball"

MAX_PLAYERS = 11
PITCH_MARGIN = 5.0  # metres a position may lie outside the pitch
RECEIVER_DISTANCE = 5.0  # metres between where a completed pass ends and its receiver
TIME_TOLERANCE = 0.001  # seconds; allows for rounding in the file


class FormatError(ValueError):
    """A file cannot be read as the shared format."""


@dataclass(frozen=True)
class ClipInfo:
    """Contents of `clip.json`."""

    match_id: str
    half: int
    start_time_s: float  # where the clip starts in the half's video
    fps: float
    pitch_length: float
    pitch_width: float
    home_side: str  # the dataset's name for the team we call Home: 'left' or 'right'
    credit: str
    model_versions: dict[str, str] = field(default_factory=dict)


@dataclass
class Clip:
    info: ClipInfo
    tracking: pd.DataFrame
    events: pd.DataFrame

    @property
    def is_labels(self) -> bool:
        """Are the positions the dataset's labels, and not our own tracking?"""
        return bool((self.tracking["source"] == "label").any())


# ---------------------------------------------------------------------------
# Reading and writing
# ---------------------------------------------------------------------------


def load_clip(folder: Path | str) -> Clip:
    """Read a clip folder. Raises `FormatError` if a file is missing or malformed."""
    folder = Path(folder)
    return Clip(
        info=_read_info(folder / "clip.json"),
        tracking=_read_table(
            folder / "tracking.csv",
            TRACKING_COLUMNS,
            integers=["frame"],
            numbers=["time_s", "x", "y"],
            optional_numbers=["confidence"],
        ),
        events=_read_events(folder / "events.csv"),
    )


def save_clip(clip: Clip, folder: Path | str) -> None:
    """Write a clip folder. Raises `FormatError` if the clip has any problem."""
    problems = validate(clip)
    if problems:
        raise FormatError("Clip not saved:\n" + "\n".join(problems))
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps(asdict(clip.info), indent=2, ensure_ascii=False)
    (folder / "clip.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    clip.tracking[TRACKING_COLUMNS].to_csv(folder / "tracking.csv", index=False, lineterminator="\n")
    events = clip.events[EVENT_COLUMNS].copy()
    events["completed"] = events["completed"].map({True: "true", False: "false"})
    events.to_csv(folder / "events.csv", index=False, lineterminator="\n")


def _read_info(path: Path) -> ClipInfo:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FormatError(f"{path.name}: file not found") from None
    except json.JSONDecodeError as error:
        raise FormatError(f"{path.name}: not valid JSON ({error})") from None
    if not isinstance(raw, dict):
        raise FormatError(f"{path.name}: must be a JSON object")

    names = {f.name for f in fields(ClipInfo)}
    missing = sorted(names - {"model_versions"} - raw.keys())
    unknown = sorted(raw.keys() - names)
    if missing or unknown:
        raise FormatError(f"{path.name}: missing fields {missing}, unknown fields {unknown}")
    for name in ("half", "start_time_s", "fps", "pitch_length", "pitch_width"):
        if isinstance(raw[name], bool) or not isinstance(raw[name], int | float):
            raise FormatError(f"{path.name}: {name} must be a number")
    for name in ("match_id", "home_side", "credit"):
        if not isinstance(raw[name], str):
            raise FormatError(f"{path.name}: {name} must be text")
    if not isinstance(raw.get("model_versions", {}), dict):
        raise FormatError(f"{path.name}: model_versions must be an object")
    return ClipInfo(**raw)


def _read_table(path: Path, columns, integers, numbers, optional_numbers=()) -> pd.DataFrame:
    """Read a CSV as text, then convert the number columns, naming the first bad row."""
    try:
        table = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    except FileNotFoundError:
        raise FormatError(f"{path.name}: file not found") from None
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as error:
        raise FormatError(f"{path.name}: not a valid CSV ({error})") from None
    if list(table.columns) != list(columns):
        raise FormatError(f"{path.name}: columns must be {list(columns)}, found {list(table.columns)}")

    for column in [*integers, *numbers, *optional_numbers]:
        text = table[column].str.strip()
        values = pd.to_numeric(text, errors="coerce").astype(float)
        bad = ~np.isfinite(values)
        if column in optional_numbers:
            bad &= text != ""
        if column in integers:
            bad |= values % 1 != 0
        if bad.any():
            row = int(np.flatnonzero(bad)[0])
            kind = "a whole number" if column in integers else "a number"
            # Line 1 of the file is the header.
            raise FormatError(f"{path.name} line {row + 2}: {column} is {text.iloc[row]!r}, not {kind}")
        table[column] = values.astype(int) if column in integers else values
    return table


def _read_events(path: Path) -> pd.DataFrame:
    events = _read_table(
        path, EVENT_COLUMNS, integers=["start_frame", "end_frame"], numbers=["end_x", "end_y"]
    )
    completed = events["completed"].str.strip().str.lower()
    if not completed.isin(["true", "false"]).all():
        raise FormatError(f"{path.name}: completed must be 'true' or 'false'")
    events["completed"] = completed == "true"
    return events


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validate(clip: Clip) -> list[str]:
    """Every problem in the clip, as sentences. An empty list means it is valid."""
    problems = [f"clip.json: {p}" for p in _info_problems(clip.info)]
    if problems:
        return problems  # the other checks rely on the frame rate and pitch size
    problems += [f"tracking.csv: {p}" for p in _tracking_problems(clip.tracking, clip.info)]
    problems += [f"events.csv: {p}" for p in _event_problems(clip.events, clip.tracking, clip.info)]
    return problems


def _info_problems(info: ClipInfo) -> list[str]:
    problems = []
    if info.half not in (1, 2):
        problems.append(f"half is {info.half}, not 1 or 2")
    if info.start_time_s < 0:
        problems.append("start_time_s is negative")
    for name in ("fps", "pitch_length", "pitch_width"):
        if not getattr(info, name) > 0:
            problems.append(f"{name} must be above 0")
    if info.home_side not in ("left", "right"):
        problems.append(f"home_side is {info.home_side!r}, not 'left' or 'right'")
    if not info.credit.strip():
        problems.append("credit is empty")
    return problems


def _tracking_problems(t: pd.DataFrame, info: ClipInfo) -> list[str]:
    if t.empty:
        return ["there are no rows"]
    problems = []

    def check(bad: pd.Series, message: str) -> None:
        """Report how many rows break a rule, with the first one as an example."""
        if bad.any():
            first = t[bad].iloc[0]
            problems.append(
                f"{message} ({int(bad.sum())} rows, first: frame {first['frame']}, id {first['track_id']!r})"
            )

    on_team = t["role"].isin(TEAM_ROLES)
    is_ball = t["role"] == "ball"

    check(~t["role"].isin(ROLES), f"role must be one of {ROLES}")
    check(~t["source"].isin(SOURCES), f"source must be one of {SOURCES}")
    check(on_team & ~t["team"].isin(TEAMS), "players and goalkeepers must be in team Home or Away")
    check(~on_team & (t["team"] != ""), "the referee and ball must have an empty team")
    check((t["track_id"] == "") | t["track_id"].str.contains("_"), "track_id is empty or has an underscore")
    check(is_ball != (t["track_id"] == BALL_ID), "the id 'ball' must be used for the ball and nothing else")

    check(t["frame"] < 0, "frame is negative")
    check((t["time_s"] - t["frame"] / info.fps).abs() > TIME_TOLERANCE, "time_s must equal frame / fps")
    check(t.duplicated(["frame", "track_id"]), "the same id appears twice in a frame")

    outside = (t["x"].abs() > info.pitch_length / 2 + PITCH_MARGIN) | (
        t["y"].abs() > info.pitch_width / 2 + PITCH_MARGIN
    )
    check(
        outside | t["x"].isna() | t["y"].isna(), f"position missing or over {PITCH_MARGIN:g} m off the pitch"
    )

    detected = t["source"] == "detected"
    check(detected & ~t["confidence"].between(0, 1), "detected rows need a confidence from 0 to 1")
    check(~detected & t["confidence"].notna(), "only detected rows may have a confidence")

    changes = t.groupby("track_id")[["team", "role"]].nunique().gt(1).any(axis=1)
    for track_id in changes[changes].index:
        problems.append(f"id {track_id!r} changes team or role during the clip")

    for team in TEAMS:
        rows = t[(t["team"] == team) & on_team]
        per_frame = rows.groupby("frame").size()
        if (per_frame > MAX_PLAYERS).any():
            frame = (per_frame > MAX_PLAYERS).idxmax()
            problems.append(
                f"{team} has {per_frame[frame]} players in frame {frame}, more than {MAX_PLAYERS}"
            )
        problems += _goalkeeper_problems(rows[rows["role"] == "goalkeeper"], team)
    return problems


def _goalkeeper_problems(goalkeeper: pd.DataFrame, team: str) -> list[str]:
    ids = sorted(goalkeeper["track_id"].unique())
    if len(ids) != 1:
        return [f"{team} must have exactly one goalkeeper, found {ids}"]
    # Home defends the -x goal and Away the +x goal. If a goalkeeper is in the
    # wrong half, the teams or the playing direction were probably swapped.
    side = -1 if team == "Home" else 1
    if goalkeeper["x"].mean() * side < 0:
        return [f"{team}'s goalkeeper is in the wrong half: Home must attack towards +x"]
    return []


def _event_problems(events: pd.DataFrame, tracking: pd.DataFrame, info: ClipInfo) -> list[str]:
    problems = []
    on_team = tracking[tracking["role"].isin(TEAM_ROLES)]
    team_of = dict(zip(on_team["track_id"], on_team["team"], strict=True))
    position = on_team.drop_duplicates(["frame", "track_id"]).set_index(["frame", "track_id"])[["x", "y"]]
    first, last = tracking["frame"].min(), tracking["frame"].max()

    for number, e in enumerate(events.itertuples(index=False), start=1):
        name = f"pass {number}"
        if not first <= e.start_frame < e.end_frame <= last:
            problems.append(f"{name}: frames {e.start_frame} to {e.end_frame} are out of order or range")
        if e.team not in TEAMS:
            problems.append(f"{name}: team is {e.team!r}, not Home or Away")
        elif team_of.get(e.from_id) != e.team:
            problems.append(f"{name}: from_id {e.from_id!r} is not a {e.team} player in the clip")
        # to_id is the intended receiver, which can be unknown if the pass failed.
        elif (e.completed or e.to_id) and team_of.get(e.to_id) != e.team:
            problems.append(f"{name}: to_id {e.to_id!r} is not a {e.team} player in the clip")
        elif e.from_id == e.to_id:
            problems.append(f"{name}: from_id and to_id are the same player")
        if (
            abs(e.end_x) > info.pitch_length / 2 + PITCH_MARGIN
            or abs(e.end_y) > info.pitch_width / 2 + PITCH_MARGIN
        ):
            problems.append(f"{name}: ends over {PITCH_MARGIN:g} m off the pitch")
        elif e.completed and team_of.get(e.to_id) == e.team and (e.end_frame, e.to_id) in position.index:
            # A large gap means the pass uses other axes or another direction.
            x, y = position.loc[(e.end_frame, e.to_id)]
            distance = np.hypot(e.end_x - x, e.end_y - y)
            if distance > RECEIVER_DISTANCE:
                problems.append(f"{name}: ends {distance:.0f} m from its receiver {e.to_id!r}")
    return problems
