"""All the steps in order: from boxes in the picture to tracks in the shared format."""

from dataclasses import dataclass

import pandas as pd

from .camera import Camera
from .clean import ball_rows, person_rows
from .follow import find_ball, find_hidden_feet, follow, join_tracks, locate
from .teams import group_shirts, look_at_shirts, name_teams, split_at_shirt_changes, track_colours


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
    people = people[people.track.isin(looks.track)]
    people = split_at_shirt_changes(people, looks, _groups(people, looks))
    looks = looks.assign(track=people.track)  # the same boxes, with the new numbers
    people = people[people.track.isin(looks.track)]
    groups = _groups(people, looks)

    people = people.assign(track=people.track.map(join_tracks(people, groups, fps)))
    names = name_teams(people, groups[groups.index.isin(people.track)], pitch)
    people = find_hidden_feet(people.join(names, on="track"), camera)
    return Tracks(people, find_ball(placed[placed.kind == "ball"], fps))


def _groups(people: pd.DataFrame, looks: pd.DataFrame) -> pd.Series:
    return group_shirts(track_colours(looks), people.groupby("track").size())
