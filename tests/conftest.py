import pandas as pd
import pytest

from football_no_options.schema import Clip, ClipInfo

FPS = 25
N_FRAMES = 50


@pytest.fixture
def clip() -> Clip:
    """A small invented clip: two teams of 11, a referee, a ball and two passes."""
    people = [("ref", "", "referee", 0.0, 5.0), ("ball", "", "ball", -10.0, 0.0)]
    for team, side in (("Home", -1), ("Away", 1)):
        for n in range(1, 12):
            role = "goalkeeper" if n == 1 else "player"
            x = side * (50.0 if n == 1 else 4.0 * n)
            people.append((f"{team[0]}{n}", team, role, x, 5.0 * n - 30.0))
    rows = [
        (frame, frame / FPS, track_id, team, role, x + 0.1 * frame / FPS, y, "detected", 0.9)
        for frame in range(N_FRAMES)
        for track_id, team, role, x, y in people
    ]
    tracking = pd.DataFrame(
        rows, columns=["frame", "time_s", "track_id", "team", "role", "x", "y", "source", "confidence"]
    )
    events = pd.DataFrame(
        [(5, 20, "Home", "H4", "H7", -28.0, 5.0, True), (30, 45, "Home", "H7", "", 10.0, 12.0, False)],
        columns=["start_frame", "end_frame", "team", "from_id", "to_id", "end_x", "end_y", "completed"],
    )
    info = ClipInfo(
        match_id="invented",
        half=1,
        start_time_s=12.0,
        fps=FPS,
        pitch_length=105.0,
        pitch_width=68.0,
        home_side="left",
        credit="Invented data for tests",
    )
    return Clip(info, tracking, events)
