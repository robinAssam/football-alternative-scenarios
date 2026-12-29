import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from football_no_options.schema import FormatError, load_clip, save_clip, validate

SCRIPT = Path(__file__).parents[1] / "scripts" / "validate_clip.py"


def set_tracking(clip, track_id, column, value, frame=None):
    rows = clip.tracking["track_id"] == track_id
    if frame is not None:
        rows &= clip.tracking["frame"] == frame
    assert rows.any()
    clip.tracking.loc[rows, column] = value


def assert_only_problem(clip, text):
    problems = validate(clip)
    assert len(problems) == 1, problems
    assert text in problems[0]


def test_valid_clip_has_no_problems(clip):
    assert validate(clip) == []


def test_save_then_load_gives_the_same_clip(clip, tmp_path):
    set_tracking(clip, "H5", "source", "interpolated")
    set_tracking(clip, "H5", "confidence", float("nan"))
    save_clip(clip, tmp_path)
    loaded = load_clip(tmp_path)
    assert loaded.info == clip.info
    pd.testing.assert_frame_equal(loaded.tracking, clip.tracking)
    pd.testing.assert_frame_equal(loaded.events, clip.events)
    assert validate(loaded) == []


def test_numeric_ids_stay_text(clip, tmp_path):
    clip.tracking["track_id"] = clip.tracking["track_id"].replace({"H4": "07"})
    clip.events["from_id"] = clip.events["from_id"].replace({"H4": "07"})
    save_clip(clip, tmp_path)
    assert load_clip(tmp_path).events["from_id"].iloc[0] == "07"


def test_invalid_clip_is_not_saved(clip, tmp_path):
    set_tracking(clip, "H5", "x", 80.0)
    with pytest.raises(FormatError, match="off the pitch"):
        save_clip(clip, tmp_path / "clip")
    assert not (tmp_path / "clip").exists()


# --- tracking rules -------------------------------------------------------


@pytest.mark.parametrize(
    ("track_id", "column", "value", "message"),
    [
        ("H5", "x", 57.6, "off the pitch"),
        ("H5", "y", -39.1, "off the pitch"),
        ("ball", "x", float("nan"), "position missing"),
        ("H5", "team", "Red", "must be in team Home or Away"),
        ("ref", "team", "Home", "must have an empty team"),
        ("H5", "source", "guessed", "source must be"),
        ("H5", "confidence", 1.2, "confidence from 0 to 1"),
        ("H5", "source", "manual", "only detected rows"),
        ("H5", "time_s", 9.0, "frame / fps"),
        ("H5", "track_id", "H_5", "underscore"),
        ("ref", "track_id", "ball", "nothing else"),
    ],
)
def test_bad_value_in_one_frame_is_reported(clip, track_id, column, value, message):
    set_tracking(clip, track_id, column, value, frame=10)
    assert any(message in p and "1 rows, first: frame 10" in p for p in validate(clip)), validate(clip)


def test_position_just_inside_the_margin_is_allowed(clip):
    set_tracking(clip, "H5", "x", 57.4)
    set_tracking(clip, "H5", "y", -38.9)
    assert validate(clip) == []


def test_unknown_role(clip):
    set_tracking(clip, "ref", "role", "coach")
    assert_only_problem(clip, "role must be one of")


def test_duplicate_player_in_a_frame(clip):
    copy = clip.tracking[(clip.tracking["track_id"] == "H5") & (clip.tracking["frame"] == 3)]
    clip.tracking = pd.concat([clip.tracking, copy], ignore_index=True)
    problems = validate(clip)
    assert any("twice in a frame" in p for p in problems)
    assert any("Home has 12 players in frame 3" in p for p in problems)


def test_twelfth_player(clip):
    extra = clip.tracking[clip.tracking["track_id"] == "A5"].assign(track_id="A12")
    clip.tracking = pd.concat([clip.tracking, extra], ignore_index=True)
    assert_only_problem(clip, "Away has 12 players in frame 0")


def test_player_changing_team(clip):
    set_tracking(clip, "ref", "role", "ball", frame=4)
    assert any("'ref' changes team or role" in p for p in validate(clip))


def test_player_may_be_missing_from_some_frames(clip):
    gap = (clip.tracking["track_id"].isin(["H5", "H1"])) & clip.tracking["frame"].between(10, 30)
    clip.tracking = clip.tracking[~gap]
    assert validate(clip) == []


def test_missing_goalkeeper(clip):
    set_tracking(clip, "H1", "role", "player")
    assert_only_problem(clip, "Home must have exactly one goalkeeper, found []")


def test_two_goalkeepers(clip):
    set_tracking(clip, "H2", "role", "goalkeeper")
    assert_only_problem(clip, "Home must have exactly one goalkeeper")


def test_swapped_playing_direction(clip):
    clip.tracking["x"] = -clip.tracking["x"]
    clip.events["end_x"] = -clip.events["end_x"]
    problems = validate(clip)
    assert len(problems) == 2
    assert all("wrong half" in p for p in problems)


def test_empty_tracking(clip):
    clip.tracking = clip.tracking.iloc[:0]
    assert "tracking.csv: there are no rows" in validate(clip)


# --- event rules ----------------------------------------------------------


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("end_frame", 4, "out of order or range"),
        ("end_frame", 50, "out of order or range"),
        ("team", "Red", "not Home or Away"),
        ("from_id", "A4", "not a Home player"),
        ("from_id", "ref", "not a Home player"),
        ("to_id", "", "not a Home player"),
        ("to_id", "A7", "not a Home player"),
        ("end_x", 58.0, "off the pitch"),
        ("end_x", 28.0, "56 m from its receiver 'H7'"),
    ],
)
def test_bad_event(clip, column, value, message):
    clip.events.loc[0, column] = value
    assert_only_problem(clip, message)


def test_pass_to_the_passer(clip):
    clip.events.loc[0, "to_id"] = "H4"
    assert any("same player" in p for p in validate(clip))


def test_clip_without_passes_is_valid(clip):
    clip.events = clip.events.iloc[:0]
    assert validate(clip) == []


# --- clip.json ------------------------------------------------------------


@pytest.mark.parametrize(
    "change", [{"half": 3}, {"start_time_s": -1.0}, {"fps": 0}, {"home_side": "north"}, {"credit": " "}]
)
def test_bad_info(clip, change):
    clip.info = replace(clip.info, **change)
    assert_only_problem(clip, next(iter(change)))


# --- files that cannot be read --------------------------------------------


@pytest.mark.parametrize("name", ["clip.json", "tracking.csv", "events.csv"])
def test_missing_file(clip, tmp_path, name):
    save_clip(clip, tmp_path)
    (tmp_path / name).unlink()
    with pytest.raises(FormatError, match=f"{name}: file not found"):
        load_clip(tmp_path)


@pytest.mark.parametrize(
    ("name", "old", "new", "message"),
    [
        ("tracking.csv", "frame,time_s", "frame,seconds", "columns must be"),
        ("tracking.csv", "\n0,0.0,ref", "\nzero,0.0,ref", "line 2: frame is 'zero', not a whole number"),
        ("tracking.csv", "\n0,0.0,ref", "\n0.5,0.0,ref", "not a whole number"),
        ("tracking.csv", "\n0,0.0,ref", "\n0,,ref", "time_s is '', not a number"),
        ("events.csv", ",true", ",maybe", "'true' or 'false'"),
        ("clip.json", '"half": 1', '"half": "first"', "half must be a number"),
        ("clip.json", '"half": 1,', "", r"missing fields \['half'\]"),
        ("clip.json", "{", "", "not valid JSON"),
    ],
)
def test_malformed_file(clip, tmp_path, name, old, new, message):
    save_clip(clip, tmp_path)
    path = tmp_path / name
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    with pytest.raises(FormatError, match=message):
        load_clip(tmp_path)


# --- command line ---------------------------------------------------------


def run_script(folder):
    return subprocess.run([sys.executable, str(SCRIPT), str(folder)], capture_output=True, text=True)


def test_script_accepts_a_valid_clip_and_rejects_a_bad_one(clip, tmp_path):
    save_clip(clip, tmp_path)
    good = run_script(tmp_path)
    assert good.returncode == 0, good.stderr
    assert "valid" in good.stdout

    info = json.loads((tmp_path / "clip.json").read_text(encoding="utf-8"))
    (tmp_path / "clip.json").write_text(json.dumps(info | {"half": 3}), encoding="utf-8")
    bad = run_script(tmp_path)
    assert bad.returncode == 1
    assert "half is 3" in bad.stdout
