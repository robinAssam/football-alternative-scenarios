import numpy as np
import pandas as pd
import pytest

from football_no_options.metrica import choose_passes, intended_receiver
from football_no_options.pass_model import PassConfig, lane_gaps, pass_chance
from football_no_options.scoring import brier, calibration, log_loss

KEEPERS = {"Home": "1", "Away": "1"}


def frame(**people) -> pd.DataFrame:
    """One frame of tracking. Each person is (x, y) or (x, y, vx, vy); the ball is at the centre."""
    row = {"ball_x": 0.0, "ball_y": 0.0}
    for name, numbers in people.items():
        x, y, vx, vy = (*numbers, 0.0, 0.0)[:4]
        row |= {f"{name}_x": x, f"{name}_y": y, f"{name}_vx": vx, f"{name}_vy": vy}
    return pd.DataFrame([row], index=[10], dtype=float)


BASE = {
    "Home_1": (-50, 0),
    "Home_7": (0, 0),
    "Home_9": (20, 0),
    "Away_1": (50, 0),
    "Away_2": (45, 10),
}


def chance(target=(20, 0), **extra):
    return pass_chance(frame(**(BASE | extra)), 10, "Home_7", target, KEEPERS)


def test_open_pass_is_very_likely_and_names_the_receiver():
    result = chance()
    assert result.chance > 0.95
    assert result.receiver == "Home_9"


def test_defender_on_the_line_lowers_the_chance_and_is_named():
    result = chance(Away_5=(10, 0))
    # Fitted on real passes: the odds fall to less than half. It is not close to zero because
    # real passes past a defender on the line are often lifted, and the data has no ball height.
    odds = result.chance / (1 - result.chance)
    open_odds = chance().chance / (1 - chance().chance)
    assert odds < 0.5 * open_odds
    assert result.lane_threat == "Away_5"
    assert result.lane_gap == pytest.approx(0)


def test_chance_rises_as_the_defender_moves_off_the_line():
    chances = [chance(Away_5=(10, y)).chance for y in (0, 1, 2, 4)]
    assert chances == sorted(chances)
    assert chances[0] < chances[-1]


def test_defender_running_into_the_lane_counts():
    # The ball passes x = 10 after 0.67 s, when this defender has run 4 m.
    assert chance(Away_5=(10, 4, 0, -6)).lane_gap < 0.3
    assert chance(Away_5=(10, 4)).lane_gap > 3.9


def test_marked_receiver_lowers_the_chance():
    assert chance(Away_5=(20, 0.5)).chance < chance().chance - 0.1


def test_passer_cannot_receive_their_own_pass():
    assert chance(target=(2, 0)).receiver != "Home_7"


def test_short_pass_has_no_lane():
    result = chance(target=(4, 0), Away_5=(2, 0))
    assert result.lane_gap is None and result.lane_threat is None


def test_players_off_the_pitch_are_ignored():
    assert chance(Away_5=(np.nan, np.nan)) == chance()


def test_both_teams_are_treated_the_same():
    swap = {"Home": "Away", "Away": "Home"}
    people = BASE | {"Away_5": (10, 1)}
    turned = {f"{swap[n.split('_')[0]]}_{n.split('_')[1]}": (-x, -y) for n, (x, y) in people.items()}
    result = pass_chance(frame(**turned), 10, "Away_7", (-20, 0), KEEPERS)
    assert result.chance == pytest.approx(chance(Away_5=(10, 1)).chance)


def test_missing_ball_is_an_error():
    tracking = frame(**BASE)
    tracking["ball_x"] = np.nan
    with pytest.raises(ValueError, match="ball"):
        pass_chance(tracking, 10, "Home_7", (20, 0), KEEPERS)


def test_lane_gap_is_the_distance_from_the_line():
    gaps = lane_gaps(np.zeros(2), np.array([20.0, 0]), np.array([[10.0, 3]]), np.zeros((1, 2)), PassConfig())
    assert gaps == pytest.approx([3])


def test_intended_receiver_is_the_teammate_in_line_even_if_the_ball_stops_early():
    row = frame(Home_7=(0, 0), Home_9=(20, 1), Home_8=(3, 9), Away_5=(8, 0)).iloc[0]
    name, meeting = intended_receiver(row, "Home_7", np.zeros(2), np.array([8.0, 0]), 15)
    assert name == "Home_9"
    assert meeting == pytest.approx([20, 1])


def test_only_ground_passes_with_a_known_result_are_chosen():
    kinds = [
        ("PASS", None),
        ("PASS", "HEAD"),
        ("BALL LOST", "INTERCEPTION"),
        ("BALL LOST", "CROSS-INTERCEPTION"),
        ("BALL LOST", "THEFT"),
        ("SHOT", None),
    ]
    events = pd.DataFrame(kinds, columns=["type", "subtype"]).assign(
        start_frame=10, start_x=0.0, start_y=0.0, end_x=10.0, end_y=0.0
    )
    chosen = choose_passes(events, frame(**BASE))
    assert list(chosen.index) == [0, 2]
    assert list(chosen.completed) == [True, False]


def test_scores():
    assert brier([1, 0], [True, False]) == 0
    assert brier([0.5, 0.5], [True, False]) == pytest.approx(0.25)
    assert log_loss([0.5, 0.5], [True, False]) == pytest.approx(np.log(2))


def test_calibration_groups_cover_every_pass():
    table = calibration([0.1, 0.2, 0.8, 0.9], [False, False, True, True], groups=2)
    assert list(table.passes) == [2, 2]
    assert list(table.real) == [0, 1]


def test_calibration_range_is_not_empty_when_every_pass_arrived():
    table = calibration([0.9] * 20, [True] * 20, groups=1)
    assert table.low[0] < 0.9
    assert table.high[0] == pytest.approx(1)
