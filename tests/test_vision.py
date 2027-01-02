from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from football_no_options.vision.camera import Camera, fit, held_out_errors, read_marked_points
from football_no_options.vision.clean import Corrections, automatic_ids, correct, person_rows, tidy
from football_no_options.vision.crossings import separate
from football_no_options.vision.detect import (
    BALL_SURE,
    COLUMNS,
    OVERLAP,
    ROWS,
    TILE,
    as_table,
    detect_frame,
    drop_repeats,
    model_names,
    overlap,
    tile_starts,
)
from football_no_options.vision.follow import find_ball, find_hidden_feet, follow, locate, not_the_ball
from football_no_options.vision.score import id_swaps, pair_up, score
from football_no_options.vision.teams import (
    COLOUR,
    group_shirts,
    name_teams,
    shirt_colour,
)

CAMERA = Camera(1500, 2000, 500, 0.0, 0.0, -0.3, 0.0, 0.0, 0.0, -50.0, 8.0)


def test_camera_looks_across_the_pitch():
    left, middle, right = CAMERA.to_pitch([[1000, 400], [2000, 400], [3000, 400]])
    assert left[0] < middle[0] < right[0]
    assert middle[0] == pytest.approx(0)
    near, far = CAMERA.to_pitch([[2000, 700], [2000, 300]])
    assert -50 < near[1] < far[1]


def test_above_the_horizon_is_nowhere():
    assert np.isnan(CAMERA.to_pitch([[2000, -200]])).all()


def test_fit_recovers_a_known_camera():
    pixels = np.array([[u, v] for u in range(200, 4000, 400) for v in (200, 300, 450, 700)], dtype=float)
    metres = CAMERA.to_pitch(pixels)
    near = np.abs(metres).max(axis=1) < 80
    assert np.abs(fit(pixels[near], metres[near]).to_pitch(pixels[near]) - metres[near]).max() < 0.05
    assert held_out_errors(pixels[near], metres[near], folds=3).max() < 0.1


def test_a_dome_is_met_before_flat_ground():
    domed = replace(CAMERA, dome=0.3)
    flat, high = CAMERA.to_pitch([[2000, 350]])[0], domed.to_pitch([[2000, 350]])[0]
    assert 0.5 < flat[1] - high[1] < 2.5  # nearer the camera
    assert domed.to_pitch([[2000, 760]])[0] == pytest.approx(CAMERA.to_pitch([[2000, 760]])[0], abs=0.2)


def test_camera_file(tmp_path):
    CAMERA.save(tmp_path / "camera.json")
    assert Camera.load(tmp_path / "camera.json") == CAMERA


def test_marked_points_use_our_axes(tmp_path):
    (tmp_path / "points.json").write_text('{"(0,0)": [10, 20], "(52.5,68)": [30, 40]}')
    pixels, metres = read_marked_points(tmp_path / "points.json")
    assert pixels.tolist() == [[10, 20], [30, 40]]
    assert metres.tolist() == [[-52.5, 34], [0, -34]]  # far left corner, near halfway line


def test_tiles_cover_the_width_and_overlap():
    starts = tile_starts(4096)
    assert starts[0] == 0 and starts[-1] + TILE == 4096
    assert all(b - a <= TILE - OVERLAP for a, b in zip(starts, starts[1:], strict=False))


def test_repeated_boxes_are_dropped_but_neighbours_stay():
    boxes = np.array([[0, 0, 10, 20, 0.7], [1, 0, 11, 20, 0.9], [8, 0, 18, 20, 0.8]], dtype=float)
    assert drop_repeats(boxes)[:, 4].tolist() == [0.9, 0.8]
    assert overlap(boxes[0], boxes[0]) == 1
    assert overlap([0, 0, 1, 1], [2, 2, 3, 3]) == 0


def _finds(tile):
    """A stand-in for the pretrained model: one person and one ball in every tile."""
    scores = np.zeros((2, 91))
    scores[0, 1], scores[1, 37] = 0.9, 0.4
    return np.array([[100, 50, 120, 100], [300, 200, 310, 210]]), scores


def test_without_a_ball_model_one_model_finds_everything():
    found = detect_frame(np.zeros((1080, TILE, 3), np.uint8), _finds)
    assert found == [
        ("person", 100, 50 + ROWS[0][0], 120, 100 + ROWS[0][0], 0.9),
        ("ball", 300, 200 + ROWS[0][0], 310, 210 + ROWS[0][0], 0.4),
    ]


def test_with_a_ball_model_the_ball_comes_from_it_alone():
    def ball(tile):
        return np.array([[400, 300, 410, 310], [500, 300, 510, 310]]), np.array([0.8, BALL_SURE - 0.01])

    found = detect_frame(np.zeros((1080, TILE, 3), np.uint8), _finds, ball)
    assert [row[0] for row in found] == ["person", "ball"]
    assert found[1][1:] == (400, 300 + ROWS[0][0], 410, 310 + ROWS[0][0], 0.8)


def test_a_ball_in_two_tiles_is_one_ball():
    width = 2 * TILE - OVERLAP

    def ball(tile):
        left = 600 if tile[0, 0, 0] == 0 else 600 - (TILE - OVERLAP)
        return np.array([[left, 300, left + 10, 310]]), np.array([0.8])

    picture = np.zeros((1080, width, 3), np.uint8)
    picture[:, TILE - OVERLAP :] = 1
    found = [row for row in detect_frame(picture, _finds, ball) if row[0] == "ball"]
    assert found == [("ball", 600, 300 + ROWS[0][0], 610, 310 + ROWS[0][0], 0.8)]


def test_models_are_named_with_the_clip(tmp_path):
    (tmp_path / "ball.onnx").write_bytes(b"a model")
    assert list(model_names(None)) == ["detector"]
    assert model_names(tmp_path / "ball.onnx")["ball_detector"].startswith("ball.onnx@")


def test_a_table_can_be_empty():
    assert as_table([]).empty and list(as_table([]).columns) == COLUMNS
    assert as_table([(0, "ball", 1.26, 2, 3, 4, 0.12345)]).iloc[0].tolist() == [
        0,
        "ball",
        1.3,
        2,
        3,
        4,
        0.123,
    ]


def walkers(paths: dict, frames: int) -> pd.DataFrame:
    """Detections of people as boxes in the picture; a path gives left and top for a frame, or None."""
    rows = [
        (f, "person", at[0], at[1], at[0] + 20, at[1] + 50, 0.9)
        for f in range(frames)
        for path in paths.values()
        if (at := path(f)) is not None
    ]
    return pd.DataFrame(rows, columns=["frame", "kind", "left", "top", "right", "bottom", "confidence"])


def test_two_people_get_two_steady_tracks():
    found = walkers({"a": lambda f: (1000 + 2 * f, 300), "b": lambda f: (1500 - 2 * f, 400)}, 40)
    tracks = follow(locate(found, CAMERA), 25)
    assert tracks.track.nunique() == 2
    assert tracks.groupby("track").top.nunique().eq(1).all()
    assert len(tracks) >= 76  # a track may need a frame or two to start


def test_locate_drops_people_off_the_pitch():
    found = walkers({"on": lambda f: (2000, 350), "behind": lambda f: (2000, 30)}, 1)
    assert locate(found, CAMERA).top.tolist() == [350]


def test_hidden_feet_are_found_from_the_height():
    # Someone stands still. In frames 20 to 24 another person covers their legs.
    found = walkers({"behind": lambda f: (2000, 300)}, 40).assign(track=1)
    legs = found.frame.between(20, 24)
    found.loc[legs, "bottom"] -= 22
    front = found[legs].assign(track=2, top=325, bottom=380)
    alone = found[found.frame == 30].assign(frame=50, bottom=328, track=1)  # crouching: nobody in front
    people = locate(pd.concat([found, front, alone], ignore_index=True), CAMERA)
    before = people[people.track == 1].set_index("frame").y
    after = find_hidden_feet(people, CAMERA).query("track == 1").set_index("frame").y
    assert before[22] - before[10] > 3
    assert after[22] == pytest.approx(before[10], abs=0.5)
    assert after[50] == before[50]


def track(number, start, frames, x, speed=0.0, y=0.0):
    f = np.arange(start, start + frames)
    return pd.DataFrame({"track": number, "frame": f, "x": x + speed * (f - start) / 25, "y": y})


def shirts(tracks, colour_of):
    """A shirt colour per box, from the team of the person really in it."""
    colours = {"blue": (58.0, 128.0, 88.0, 65.0), "white": (96.0, 127.0, 128.0, 8.0)}
    return pd.DataFrame([colours[colour_of(row)] for row in tracks.itertuples()], index=tracks.index)


def boxed(tracks):
    """Boxes 20 pixels wide, at 20 pixels per metre."""
    left = 1000 + 20 * tracks.x
    top = 300 - 20 * tracks.y
    return tracks.assign(left=left, right=left + 20, top=top, bottom=top + 50).reset_index(drop=True)


def test_a_broken_track_is_joined_to_the_right_one():
    # 1 runs at 5 m/s and is lost for a second. 2 continues it; 3 is too far away; 4 wears another shirt.
    tracks = boxed(
        pd.concat(
            [track(1, 0, 50, 0, 5), track(2, 75, 50, 15, 5), track(3, 75, 50, 40), track(4, 75, 50, 15, y=4)]
        )
    )
    people = separate(tracks, shirts(tracks, lambda row: "white" if row.track == 4 else "blue"), 25)
    who = people.groupby(tracks.track).track.first()
    assert who[1] == who[2]
    assert who.nunique() == 3


def test_people_seen_together_are_never_joined():
    tracks = boxed(pd.concat([track(1, 0, 50, 0), track(2, 30, 50, 0, y=5)]))
    assert separate(tracks, shirts(tracks, lambda row: "blue"), 25).track.nunique() == 2


def test_people_who_cross_keep_their_own_shirts():
    # Blue runs right and white runs left. They meet in frame 50, where the tracker mixes them up.
    right, left = track(1, 0, 101, -8, 4), track(2, 0, 101, 8, -4)
    late = right.frame > 50
    right.loc[late, "track"], left.loc[late, "track"] = 2, 1
    tracks = boxed(pd.concat([right.assign(real="blue"), left.assign(real="white")]))
    people = separate(tracks, shirts(tracks, lambda row: row.real), 25)
    assert people.track.nunique() == 2
    assert people.groupby("track").real.nunique().eq(1).all()
    assert len(people) == len(tracks)


def test_ball_path_ignores_spare_balls_and_impossible_jumps():
    rows = [(f, 5000, 100, 0.9, 40.0, 30.0) for f in range(200)]  # lying beside the pitch
    rows += [(f, 1000 + 5 * f, 300, 0.4, 0.2 * f, 0.0) for f in range(200) if f % 3]
    rows += [(50, 3000, 300, 0.8, -50.0, 0.0)]  # a shoe, far away for one frame
    balls = pd.DataFrame(rows, columns=["frame", "left", "top", "confidence", "x", "y"])
    path = find_ball(balls, 25)
    assert path.frame.is_unique
    assert (path.y == 0).all() and (path.x >= 0).all()
    assert len(path) > 120


def test_penalty_spots_and_flags_are_not_the_ball():
    columns = ["frame", "left", "top", "right", "bottom", "x", "y"]
    balls = pd.DataFrame(
        [
            (0, 500, 500, 510, 510, 41.4, 0.1),  # the penalty spot
            (0, 100, 140, 110, 150, 20.0, -34.0),  # in an official's hand
            (1, 100, 140, 110, 150, 20.0, -34.0),  # the same place when nobody is there
            (0, 700, 500, 710, 510, 0.0, 0.0),
        ],
        columns=columns,
    )
    official = pd.DataFrame([(0, 90, 100, 120, 200, 20.0, -34.0)], columns=columns)
    assert not_the_ball(balls, official).tolist() == [True, True, False, False]


def test_weak_sightings_do_not_add_up():
    weak = [(f, 100 + 9 * f, 100, 0.12, 30.0, 30.0) for f in range(100)]
    real = [(f, 1000 + 9 * f, 300, 0.6, 0.2 * f, 0.0) for f in range(40, 50)]
    balls = pd.DataFrame(weak + real, columns=["frame", "left", "top", "confidence", "x", "y"])
    assert find_ball(balls, 25).frame.tolist() == list(range(40, 50))


def test_shirt_colour_ignores_grass():
    picture = np.zeros((100, 60, 3), np.uint8)
    picture[:] = (60, 160, 50)  # grass
    picture[10:60, 20:40] = (30, 60, 200)  # a blue shirt
    light, a, b, colourful = shirt_colour(picture, (15, 0, 45, 100))
    assert b < 90  # clearly blue
    assert shirt_colour(picture, (0, 60, 10, 90)) is None  # only grass


SHIRTS = pd.DataFrame(
    [
        (150, 125, 85, 150),  # blue
        (145, 128, 88, 130),
        (240, 127, 128, 15),  # white
        (190, 130, 115, 40),  # white, in shade
        (48, 128, 120, 15),  # black
        (143, 116, 184, 130),  # yellow
        (161, 158, 143, 100),  # red
    ],
    index=range(1, 8),
    columns=COLOUR,
)


def test_teams_goalkeepers_and_referee():
    group = group_shirts(SHIRTS, pd.Series(100, index=SHIRTS.index))
    assert group[1] == group[2] != group[3] == group[4]
    assert (group[[5, 6, 7]] == "other").all()
    places = {1: -20, 2: 10, 3: 0, 4: 30, 5: 5, 6: -45, 7: 48}
    tracks = pd.concat([track(n, 0, 100, x) for n, x in places.items()] + [track(8, 0, 100, 5, y=34.8)])
    names = name_teams(tracks, pd.concat([group, pd.Series({8: "one"})]))
    assert names.team.tolist() == ["Home", "Home", "Away", "Away", "", "Home", "Away", ""]
    assert names.role[6] == names.role[7] == "goalkeeper"
    assert names.role[5] == names.role[8] == "referee"  # 8 stands outside the lines


def test_a_referee_is_not_taken_for_a_goalkeeper_in_the_teams_shirt():
    group = pd.Series({1: "one", 2: "one", 3: "two", 4: "other", 5: "other"})
    places = {1: -40, 2: -10, 3: 10, 4: -5, 5: 45}
    names = name_teams(pd.concat([track(n, 0, 100, x) for n, x in places.items()]), group)
    assert names.role.tolist() == ["goalkeeper", "player", "player", "referee", "goalkeeper"]


def test_someone_behind_the_goal_is_not_the_goalkeeper():
    group = pd.Series({1: "one", 2: "one", 3: "two", 4: "other", 5: "other", 6: "one"})
    places = {1: -37, 2: -10, 3: 10, 4: 43, 5: 53.5, 6: -53}
    names = name_teams(pd.concat([track(n, 0, 100, x) for n, x in places.items()]), group)
    assert names.role.tolist() == ["goalkeeper", "player", "player", "goalkeeper", "referee", "referee"]


def test_nobody_is_goalkeeper_when_the_goal_is_out_of_view():
    group = pd.Series({1: "one", 2: "one", 3: "two", 4: "other"})
    places = {1: -37, 2: -10, 3: 10, 4: 15}
    names = name_teams(pd.concat([track(n, 0, 100, x) for n, x in places.items()]), group)
    assert names.role.tolist() == ["goalkeeper", "player", "player", "referee"]


def people():
    tracks = pd.concat([track(1, 0, 50, 0, 5), track(2, 0, 30, 20), track(2, 38, 12, 20)])
    return tracks.assign(confidence=0.9, role="player", team=tracks.track.map({1: "Home", 2: "Away"}))


def test_short_gaps_are_filled_and_long_ones_are_not():
    rows = person_rows(people())
    table = tidy(rows, 25, 50)
    filled = table[table.source == "interpolated"]
    assert filled.frame.tolist() == list(range(30, 38))
    assert filled.confidence.isna().all()
    assert len(tidy(rows, 25, 50, fill=5)) == 92


def test_tidy_keeps_a_steady_run_and_removes_one_bad_box():
    rows = person_rows(people())
    rows.loc[(rows.track_id == "H1") & (rows.frame == 25), "x"] += 8
    x = tidy(rows, 25, 50).query("track_id == 'H1'").set_index("frame").x
    assert x[25] == pytest.approx(5, abs=0.3)
    assert x[40] == pytest.approx(8, abs=0.3)


def test_corrections():
    rows = person_rows(people())
    assert automatic_ids(people()) == {1: "H1", 2: "A1"}
    fixed = correct(
        rows,
        Corrections(
            names={"H1": "H36", "A1": "A8"},
            moves=[{"id": "A1", "first": 38, "last": 49, "to": "H7"}],
            ball={3: [2000, 400], 23: [2200, 400]},
            ball_lines=[[3, 23]],
        ),
        CAMERA,
    )
    assert set(fixed.track_id) == {"H36", "A8", "H7", "ball"}
    assert set(fixed[fixed.track_id == "H7"].team) == {"Home"}
    ball = fixed[fixed.track_id == "ball"].set_index("frame").sort_index()
    assert ball.index.tolist() == list(range(3, 24))
    assert ball.x[3] == pytest.approx(0) and ball.x[13] == pytest.approx(ball.x[23] / 2)
    assert (ball.source[3], ball.source[13]) == ("manual", "interpolated")
    with pytest.raises(ValueError, match="unknown"):
        correct(rows, Corrections(ball={3: [2000, 400]}, ball_lines=[[3, 23]]), CAMERA)
    assert "A1" not in set(correct(rows, Corrections(drop=["A1"])).track_id)
    with pytest.raises(ValueError, match="H9"):
        correct(rows, Corrections(names={"H9": "H1"}))


def labels_and_ours():
    frames = range(60)
    labels = pd.DataFrame(
        [(f, i, "Home", "player", x, 0.0) for f in frames for i, x in (("H7", 0.0), ("H8", 20.0))]
        + [(f, "ball", "", "ball", 0.0, 0.0) for f in frames],
        columns=["frame", "track_id", "team", "role", "x", "y"],
    )
    ours = labels.assign(x=labels.x + 1)
    return labels, ours


def test_score_of_a_steady_offset():
    labels, ours = labels_and_ours()
    result = score(ours, labels)
    assert result["players found within 2 m"] == 1
    assert result["median distance (m)"] == pytest.approx(1)
    assert (result["id swaps"], result["ids on the right team"]) == (0, 1)
    assert result["ball: median distance (m)"] == pytest.approx(1)


def test_a_missing_player_and_a_swap_are_counted():
    labels, ours = labels_and_ours()
    ours = ours[(ours.track_id != "H8") | (ours.frame < 30)]
    assert score(ours, labels)["players found within 2 m"] == pytest.approx(0.75)
    labels, ours = labels_and_ours()
    late = ours.frame >= 30
    ours.loc[late, "track_id"] = ours.track_id[late].replace({"H7": "H8", "H8": "H7"})
    assert id_swaps(pair_up(ours, labels)) == 2
