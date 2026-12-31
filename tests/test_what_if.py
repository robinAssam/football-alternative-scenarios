from dataclasses import replace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pitch_control.model import pitch_control_at_points

from football_no_options.api import Source, create_app
from football_no_options.safety import percentiles, safety
from football_no_options.schema import load_clip, save_clip
from football_no_options.threat import grid, solve, threat
from football_no_options.what_if import WhatIf, WhatIfError, smooth, wide_table

SAMPLE = "data/sample"
LOST_PASS = 441  # A8 plays the ball that is cut out


@pytest.fixture(scope="module")
def engine():
    return WhatIf(load_clip(SAMPLE))


def ask(engine, **changes):
    return engine.ask(**({"frame": LOST_PASS, "passer_id": "A8", "receiver_id": "A6"} | changes))


def test_answer_makes_sense(engine):
    answer = ask(engine)
    assert 0 < answer.chance_low <= answer.chance <= answer.chance_high < 1
    assert answer.value_low <= answer.value <= answer.value_high
    assert answer.receiver_id == "A6"


def test_same_question_same_answer(engine):
    assert ask(engine) == ask(engine)


def test_moving_a_defender_onto_the_receiver_lowers_the_chance(engine):
    before = ask(engine)
    after = ask(engine, moved={"H7": before.target})
    assert after.chance < before.chance - 0.1
    assert ask(engine) == before  # the clip itself is untouched


def test_moving_a_defender_onto_the_line_names_them(engine):
    target = ask(engine).target
    row = engine.table.loc[LOST_PASS]
    middle = ((target[0] + row.ball_x) / 2, (target[1] + row.ball_y) / 2)
    answer = ask(engine, moved={"H9": middle})
    assert answer.threat_id == "H9"
    assert answer.threat_gap < 1.5


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"frame": 9999}, "no frame"),
        ({"passer_id": "A77"}, "A77 is not on the pitch"),
        ({"receiver_id": "A8"}, "teammate"),
        ({"receiver_id": "H7"}, "teammate"),
        ({"receiver_id": None}, "where"),
        ({"receiver_id": None, "target": (60, 0)}, "on the pitch"),
        ({"moved": {"A8": (0, 0)}}, "cannot be moved"),
        ({"moved": {"H77": (0, 0)}}, "H77 is not on the pitch"),
    ],
)
def test_impossible_questions_are_explained(engine, changes, message):
    with pytest.raises(WhatIfError, match=message):
        ask(engine, **changes)


def test_real_passes_are_scored_without_their_result(engine):
    answers = [engine.real(i) for i in range(len(engine.clip.events))]
    assert all(0 < a.chance < 1 for a in answers)
    completed = engine.clip.events.completed
    assert [a.receiver_id for a, ok in zip(answers, completed, strict=True) if ok] == [
        i for i in engine.clip.events.to_id if i
    ]
    lost = answers[list(completed).index(False)]
    assert lost.receiver_id.startswith("A")
    # Aimed at a teammate, not at the point where it was cut out.
    assert lost.target != (-13.62, -28.28)


def test_smoothing_recovers_speed_from_rounded_positions():
    seconds = np.arange(200) / 25
    x = np.round(4 * seconds / 1.05) * 1.05  # 4 m/s, rounded to the dataset's grid
    _, velocity = smooth(x[:, None], 25, 51)
    assert velocity[30:-30] == pytest.approx(4, abs=0.35)


def test_wide_table_keeps_gaps(clip):
    gap = (clip.tracking.track_id == "H5") & (clip.tracking.frame == 3)
    clip.tracking = clip.tracking[~gap]
    table = wide_table(clip)
    assert list(table.index[table.Home_5_x.isna()]) == [3]
    assert table.Home_6_x.notna().all()
    assert not any(c.startswith("ref") for c in table)


def test_threat_grows_towards_goal_and_is_the_same_for_both_teams():
    size = 105, 68
    along = [threat((x, 0), "Home", *size) for x in (-40, 0, 30, 48)]
    assert along == sorted(along)
    assert threat((30, 10), "Home", *size) == pytest.approx(threat((-30, -10), "Away", *size))
    assert threat((99, 99), "Home", *size) == pytest.approx(grid()[-1, -1])


def test_threat_of_a_small_invented_pitch():
    # Zone 1 always shoots and scores half the time. Zone 0 always moves, reaching zone 1 half the time.
    result = solve(np.array([0, 10]), np.array([0, 5]), np.array([10, 0]), np.array([[0, 5], [0, 0]]))
    assert result == pytest.approx([0.25, 0.5])


def test_api(clip, tmp_path):
    save_clip(clip, tmp_path / "clip")
    client = TestClient(
        create_app(
            {"test": Source(tmp_path / "clip", tmp_path / "clip" / "video.mp4")}, page=tmp_path / "none"
        )
    )
    question = {
        "frame": 5,
        "passer_id": "H4",
        "target": [-10, 5],
        "moved": [{"id": "A5", "x": 0, "y": 0}, {"id": "H7", "x": -20, "y": 9}],
    }
    answer = client.post("/clips/test/what-if", json=question)
    assert answer.status_code == 200
    assert answer.json()["target"] == [-10, 5]

    impossible = client.post("/clips/test/what-if", json=question | {"passer_id": "H40"})
    assert (impossible.status_code, impossible.json()["detail"]) == (
        422,
        "Player H40 is not on the pitch here.",
    )
    assert client.post("/clips/test/what-if", json=question | {"passer_id": "nobody"}).status_code == 422
    assert client.post("/clips/other/what-if", json=question).status_code == 404

    control = client.post("/clips/test/pitch-control", json={"frame": 5, "team": "Home"}).json()
    assert len(control["home"]) == control["columns"] * control["rows"]
    assert client.post("/clips/test/pitch-control", json={"frame": 999, "team": "Home"}).status_code == 422
    strange = {"frame": 5, "team": "Home", "moved": [{"id": "?", "x": 0, "y": 0}]}
    assert client.post("/clips/test/pitch-control", json=strange).status_code == 422

    assert client.get("/clips/test/passes/0/estimate").json()["receiver_id"] == "H7"
    assert client.get("/clips/test/passes/2/estimate").status_code == 404


def test_safety_is_a_percentile_of_real_passes():
    assert len(percentiles()) == 101
    scores = [safety(chance) for chance in np.linspace(0, 1, 201)]
    assert scores == sorted(scores)
    assert (scores[0], scores[-1]) == (1, 99)
    assert safety(percentiles()[50]) == pytest.approx(50, abs=1)


def test_the_suggested_passes_at_the_lost_pass(engine):
    lost = list(engine.clip.events.completed).index(False)
    real, suggested = engine.real(lost), engine.suggested(lost)
    assert (real.receiver_id, suggested[0].receiver_id) == ("A18", "A6")
    chances = [option.chance for option in suggested]
    assert chances == sorted(chances, reverse=True)
    for option in suggested:
        assert option.safety >= real.safety + 10
        assert not option.offside
        assert option.safety_low <= option.safety <= option.safety_high


def test_nothing_is_suggested_for_the_safest_pass(engine):
    index = next(i for i in range(len(engine.clip.events)) if engine.real(i).safety > 89)
    assert engine.suggested(index) == []


def test_pitch_control_follows_the_players(engine):
    before, _ = engine.control(LOST_PASS, "Away")
    assert before.shape == (32, 50)  # rows from the bottom, columns from Home's goal
    assert before.min() >= 0 and before.max() <= 1
    keepers = engine.clip.tracking[
        (engine.clip.tracking.frame == LOST_PASS) & (engine.clip.tracking.role == "goalkeeper")
    ]
    for keeper in keepers.itertuples():
        there = before[int((keeper.y + 34) / 68 * 32), int((keeper.x + 52.5) / 105 * 50)]
        assert there > 0.9 if keeper.team == "Home" else there < 0.1

    corner = before[-1, -1]  # top right, far from Home
    after, _ = engine.control(LOST_PASS, "Away", {"H7": (52, 33)})
    assert after[-1, -1] > corner + 0.3
    assert (engine.control(LOST_PASS, "Away")[0] == before).all()


def test_several_players_can_be_moved_together(engine):
    lost, _ = engine.control(LOST_PASS, "Away")
    moves = {"H7": (45, 30), "H9": (45, -30), "H21": (30, 0)}
    together, _ = engine.control(LOST_PASS, "Away", moves)
    for player, (x, y) in moves.items():
        cell = int((y + 34) / 68 * 32), int((x + 52.5) / 105 * 50)
        assert abs(together[cell] - lost[cell]) > 0.05, player
    assert not np.allclose(together, engine.control(LOST_PASS, "Away", {"H7": (45, 30)})[0])

    target = ask(engine).target
    row = engine.table.loc[LOST_PASS]
    lane = [(target[0] * w + row.ball_x * (1 - w), target[1] * w + row.ball_y * (1 - w)) for w in (0.4, 0.6)]
    one = ask(engine, moved={"H9": lane[0]})
    both = ask(engine, moved={"H9": lane[0], "H7": lane[1]})
    assert both.chance < one.chance < ask(engine).chance


def test_a_player_moved_offside_is_named_and_wins_nothing(engine):
    """Away attacks to the left, so past Home's last defenders is offside."""
    behind = (-45, 25)
    cell = int((behind[1] + 34) / 68 * 32), int((behind[0] + 52.5) / 105 * 50)
    before, offside = engine.control(LOST_PASS, "Away")
    after, now = engine.control(LOST_PASS, "Away", {"A6": behind})
    assert "A6" not in offside and "A6" in now
    assert after[cell] == pytest.approx(before[cell], abs=0.05)


def test_pitch_control_agrees_with_the_model_behind_the_passes(engine):
    row = engine.table.loc[[LOST_PASS]]
    centre = np.array([[1.05, 1.0625]])  # the middle of the cell just right of and above the centre spot
    point = pitch_control_at_points(row, LOST_PASS, "Away", engine.goalkeepers, centre)
    assert engine.control(LOST_PASS, "Away")[0][16, 25] == pytest.approx(point.defence[0], abs=0.011)


def test_pitch_control_needs_the_ball(clip):
    tracking = clip.tracking[~((clip.tracking.frame == 5) & (clip.tracking.role == "ball"))]
    with pytest.raises(WhatIfError, match="ball's position is unknown"):
        WhatIf(replace(clip, tracking=tracking)).control(5, "Home")
