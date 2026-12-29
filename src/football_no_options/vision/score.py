"""How close is our tracking to the dataset's labels?

The labels come from another tracking system and are rounded to about a metre,
so this measures agreement with it, not the true error.
"""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from ..schema import BALL_ID, TEAM_ROLES

FOUND = 2.0  # metres: closer than this to its label, a player counts as found
SAME_PERSON = 4.0  # metres: furthest pair that can be the same person when comparing ids
LASTING = 13  # frames: a shorter change of id is two people passing each other, not a swap


def pair_up(ours: pd.DataFrame, labels: pd.DataFrame, limit: float = SAME_PERSON) -> pd.DataFrame:
    """The best one-to-one pairs in each frame: `frame`, `label`, `ours`, teams and `distance`."""
    mine = dict(list(ours[ours.role != "ball"].groupby("frame")))
    pairs = []
    for frame, there in labels[labels.role.isin(TEAM_ROLES)].groupby("frame"):
        here = mine.get(frame)
        if here is None:
            continue
        away = np.hypot(
            there.x.to_numpy()[:, None] - here.x.to_numpy(), there.y.to_numpy()[:, None] - here.y.to_numpy()
        )
        for i, j in zip(*linear_sum_assignment(np.minimum(away, limit * 2)), strict=True):
            if away[i, j] <= limit:
                a, b = there.iloc[i], here.iloc[j]
                pairs.append(
                    (frame, a.track_id, b.track_id, a.team, b.team, away[i, j], b.x - a.x, b.y - a.y)
                )
    return pd.DataFrame(
        pairs, columns=["frame", "label", "ours", "label_team", "team", "distance", "dx", "dy"]
    )


def id_swaps(pairs: pd.DataFrame, lasting: int = LASTING) -> int:
    """How often a labelled player's id in our tracks changes for at least `lasting` frames."""
    swaps = 0
    for _, own in pairs.sort_values("frame").groupby("label"):
        run = (own.ours != own.ours.shift()).cumsum()
        runs = own.groupby(run).ours.agg(["first", "size"])
        steady = runs[runs["size"] >= lasting]["first"]
        swaps += int((steady != steady.shift()).sum()) - 1 if len(steady) else 0
    return swaps


def score(ours: pd.DataFrame, labels: pd.DataFrame) -> dict[str, float]:
    pairs = pair_up(ours, labels)
    expected = labels.role.isin(TEAM_ROLES).sum()
    ball = ours[ours.role == "ball"].merge(labels[labels.track_id == BALL_ID], on="frame")
    ball_away = np.hypot(ball.x_x - ball.x_y, ball.y_x - ball.y_y)
    main = pairs.groupby("ours").label_team.agg(lambda t: t.mode().iloc[0])
    team = pairs.drop_duplicates("ours").set_index("ours").team
    return {
        "players found within 2 m": (pairs.distance <= FOUND).sum() / expected,
        "players found within 4 m": len(pairs) / expected,
        "median distance (m)": pairs.distance.median(),
        "95% within (m)": pairs.distance.quantile(0.95),
        "id swaps": id_swaps(pairs),
        "ids": pairs.ours.nunique(),
        "ids on the right team": (main == team.reindex(main.index)).mean(),
        "ball: share of frames": ours[ours.role == "ball"].frame.nunique() / labels.frame.nunique(),
        "ball: median distance (m)": ball_away.median() if len(ball) else float("nan"),
    }
