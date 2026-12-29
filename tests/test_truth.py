"""Conversion of dataset labels, using small files shaped like the real ones."""

import io
import json

import numpy as np
import pandas as pd
import pytest

from football_no_options.dataset import read_label_slice, video_frame
from football_no_options.schema import validate
from football_no_options.truth import build_clip, load_passes

FIRST, LAST = 101, 160
# player id, side, shirt, role, x along the pitch, y towards the camera
PLAYERS = [
    (11, "left", "1", "goalkeeper", -48.3, 0.0),
    (12, "left", "8", "player", -10.5, 13.6),
    (13, "left", "9", "player", 10.5, 20.4),
    (21, "right", "1", "goalkeeper", 48.3, 0.0),
    (22, "right", "8", "player", 21.0, -13.6),
    (23, "right", "9", "player", 0.0, -20.4),
]


def label(frame, player):
    player_id, side, shirt, role, x, y = player
    return {
        "id": f"3903{frame:06d}01",
        "image_id": f"3903{frame:06d}",
        "supercategory": "object",
        "attributes": {"role": role, "jersey": shirt, "team": side, "player_id": player_id},
        "bbox_pitch": {"x_bottom_middle": x, "y_bottom_middle": y},
    }


@pytest.fixture
def records():
    return [label(frame, player) for frame in range(FIRST, LAST + 1) for player in PLAYERS]


@pytest.fixture
def ball_file(tmp_path):
    n = 300
    x = np.full(n, 5.25, dtype=np.float32)
    x[119] = np.nan  # frame 120 has no ball
    np.savez(tmp_path / "ball.npz", frame=np.arange(1, n + 1), x=x, y=np.full(n, 6.8, dtype=np.float32))
    return tmp_path / "ball.npz"


@pytest.fixture
def passes(tmp_path):
    """A pass by each side, in the provider's axes and 1.04 s ahead of the video."""

    def event(frame, player, kinds, receiver=None, end=(np.nan, np.nan)):
        # The provider's x runs across the pitch and its y along it, seen from
        # the acting team's side.
        side = 1 if player < 20 else -1
        across, along = (end[1] * side + 34) / 68, (end[0] * side + 52.5) / 105
        time = (frame - 1) * 40 + 1040
        return (player, time, "FIRST_HALF", kinds, receiver, across, along)

    rows = [
        event(110, 12, "passSucceeded shortPassSucceeded", 13, (10.5, 20.4)),
        event(120, 22, "possession"),  # someone else's event must not end the pass
        event(125, 13, "passReceived"),
        event(130, 22, "passReceived passSucceeded", 23, (0.0, -20.4)),
        event(140, 23, "passReceived crossFailed", None, (-40.0, 5.0)),
        event(150, 11, "intercept"),
        event(158, 11, "passSucceeded", 12, (-10.5, 13.6)),
        event(170, 12, "passReceived"),  # after the clip ends
    ]
    columns = ["player_id", "event_time", "event_period", "event_types", "relative_player_id"]
    events = pd.DataFrame(rows, columns=[*columns, "relative_x", "relative_y"])
    events.to_csv(tmp_path / "events.csv", index=False)
    actions = [
        {"gameTime": "1 - 0:04", "label": "PASS", "position": str((f - 1) * 40), "frame": f, "player_id": p}
        for f, p in ((110, "12"), (130, "22"), (158, "11"))
    ]
    (tmp_path / "actions.json").write_text(json.dumps({"actions": actions}), encoding="utf-8")
    return load_passes(tmp_path / "events.csv", tmp_path / "actions.json", half=1)


def test_clip_is_valid_and_in_our_coordinates(records, ball_file, passes):
    clip = build_clip(records, ball_file, passes, "117093", 1, FIRST, LAST)
    assert validate(clip) == []
    assert clip.info.home_side == "left"
    assert clip.info.start_time_s == 4.0
    assert clip.tracking["frame"].agg(["min", "max"]).tolist() == [0, LAST - FIRST]

    h9 = clip.tracking[clip.tracking["track_id"] == "H9"].iloc[0]
    assert (h9["team"], h9["x"], h9["y"]) == ("Home", 10.5, -20.4)  # y now points away from the camera
    ball = clip.tracking[clip.tracking["track_id"] == "ball"]
    assert (ball["x"].iloc[0], ball["y"].iloc[0]) == (5.25, -6.8)
    assert 120 - FIRST not in set(ball["frame"])


def test_passes_of_both_teams(records, ball_file, passes):
    events = build_clip(records, ball_file, passes, "117093", 1, FIRST, LAST).events
    assert len(events) == 3  # the one received after the clip is left out
    home, away, lost = events.itertuples(index=False)
    assert (home.start_frame, home.end_frame, home.from_id, home.to_id) == (9, 24, "H8", "H9")
    assert (home.end_x, home.end_y) == (10.5, -20.4)
    assert (away.from_id, away.to_id, away.end_x, away.end_y) == ("A8", "A9", 0.0, 20.4)
    assert (lost.from_id, lost.to_id, lost.completed) == ("A9", "", False)
    assert (lost.end_frame, lost.end_x, lost.end_y) == (150 - FIRST, -40.0, -5.0)


def test_home_is_the_team_defending_the_left_goal(records, ball_file, passes):
    for record in records:
        attributes = record["attributes"]
        attributes["team"] = "right" if attributes["team"] == "left" else "left"
    clip = build_clip(records, ball_file, passes, "117093", 1, FIRST, LAST)
    assert clip.info.home_side == "right"
    assert validate(clip) == []


def test_event_files_that_do_not_match_are_rejected(tmp_path, passes):
    path = tmp_path / "events.csv"
    events = pd.read_csv(path)
    events["event_time"] += np.arange(len(events)) * 777
    events.to_csv(path, index=False)
    with pytest.raises(ValueError, match="do not line up"):
        load_passes(path, tmp_path / "actions.json", half=1)


@pytest.mark.parametrize(("first", "last"), [(1, 3), (101, 160), (298, 300), (250, 250)])
@pytest.mark.parametrize("chunk", [5_000, 40_000])
def test_only_the_wanted_labels_are_read(first, last, chunk):
    frames = range(1, 301)
    pitch = [{"image_id": f"3903{f:06d}", "supercategory": "pitch", "lines": [0.5] * 20} for f in frames]
    document = {
        "info": {"id": "903"},
        "images": [{"is_labeled": True, "image_id": f"3903{f:06d}"} for f in frames],
        "annotations": [
            r for f in frames for r in [label(f, PLAYERS[0]), label(f, PLAYERS[1]), pitch[f - 1]]
        ],
        "categories": [{"supercategory": "object", "id": 1, "name": "player"}],
    }
    data = json.dumps(document, indent=4).encode()
    found = read_label_slice(io.BytesIO(data), len(data), first, last, chunk=chunk)
    assert [video_frame(r) for r in found] == [f for f in range(first, last + 1) for _ in range(2)]
