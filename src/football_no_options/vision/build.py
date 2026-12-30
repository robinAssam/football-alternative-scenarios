"""All the steps in order: from boxes in the picture to tracks in the shared format."""

from dataclasses import dataclass

import pandas as pd

from .camera import Camera
from .clean import ball_rows, person_rows
from .crossings import separate, touching
from .follow import find_ball, find_hidden_feet, follow, locate, not_the_ball
from .teams import COLOUR, WEIGHTS, group_shirts, look_at_shirts, name_teams, track_colours


@dataclass(frozen=True)
class Tracks:
    people: pd.DataFrame  # a row per box, with `track`, `team` and `role`
    ball: pd.DataFrame

    def rows(self) -> pd.DataFrame:
        """Everything with automatic ids, before corrections and tidying."""
        return pd.concat([person_rows(self.people), ball_rows(self.ball)], ignore_index=True)


def build(detections: pd.DataFrame, camera: Camera, pictures, fps: float, pitch=(105.0, 68.0), tracker=None):
    """Track everyone on the pitch. `pictures` yields (frame number, RGB picture) in order."""
    placed = locate(detections, camera, pitch)
    people = follow(placed[placed.kind == "person"], fps, tracker)

    looks = look_at_shirts(people, pictures)
    people = separate(people, looks[COLOUR] * WEIGHTS, fps)

    # Teams, from the frames where nobody is in the way.
    looks = looks.drop(columns="track").join(people.track[~touching(people)], how="inner")
    people = people[people.track.isin(looks.track)]
    groups = group_shirts(track_colours(looks), people.groupby("track").size())
    names = name_teams(people, groups, pitch)
    people = find_hidden_feet(people.join(names, on="track"), camera)
    balls = placed[placed.kind == "ball"]
    balls = balls[~not_the_ball(balls, people[people.role == "referee"], pitch)]
    return Tracks(people, find_ball(balls, fps))
