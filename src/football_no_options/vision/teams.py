"""Who plays for whom? Decided by shirt colour, over a whole track."""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage

SAME_SHIRT = 38.0  # in weighted units. On the sample, same shirts are within 25 and others over 50 apart
COLOUR = ["light", "a", "b", "colourful"]  # Lab, and how far from grey
# Brightness and colourfulness count less: shade changes them more than it changes the hue.
WEIGHTS = np.array([0.4, 1, 1, 0.5])
KEEPER_AREA = 30.0  # metres from the goal line: a keeper comes out this far when their team attacks


def shirt_colour(picture: np.ndarray, box) -> np.ndarray | None:
    """Middle colour of the chest in an RGB frame, as `COLOUR`, ignoring grass. None if too little is seen."""
    import cv2

    left, top, right, bottom = box
    w, h = right - left, bottom - top
    chest = picture[int(top + 0.18 * h) : int(top + 0.5 * h), int(left + 0.25 * w) : int(right - 0.25 * w)]
    if chest.size == 0:
        return None
    hue, strength, _ = cv2.cvtColor(chest, cv2.COLOR_RGB2HSV).reshape(-1, 3).T
    shirt = ~((hue > 35) & (hue < 85) & (strength > 70))
    if shirt.sum() < 6:
        return None
    lab = cv2.cvtColor(chest, cv2.COLOR_RGB2LAB).reshape(-1, 3)
    colourful = np.ptp(chest.reshape(-1, 3), axis=1)  # near 0 for white, grey and black
    return np.median(np.c_[lab, colourful][shirt], axis=0)


def look_at_shirts(tracks: pd.DataFrame, pictures) -> pd.DataFrame:
    """The shirt colour in every box, where enough of it is seen. The index is that of the box in `tracks`."""
    looks = []
    by_frame = dict(list(tracks.groupby("frame")))
    for frame, picture in pictures:
        if frame not in by_frame:
            continue
        for row in by_frame[frame].itertuples():
            colour = shirt_colour(picture, (row.left, row.top, row.right, row.bottom))
            if colour is not None:
                looks.append((row.Index, row.track, frame, *colour))
    return pd.DataFrame(looks, columns=["box", "track", "frame", *COLOUR]).set_index("box")


def track_colours(looks: pd.DataFrame) -> pd.DataFrame:
    """One colour per track: the middle of many looks, so a bad frame does not matter."""
    return looks.groupby("track")[COLOUR].median()


def group_shirts(colours: pd.DataFrame, frames: pd.Series) -> pd.Series:
    """'one' and 'two' for the two most common shirts, 'other' for the rest.

    `frames` is how long each track lasts: a team is the shirts seen most.
    """
    points = colours[COLOUR].to_numpy(float) * WEIGHTS
    if len(points) < 2:
        return pd.Series("other", index=colours.index)
    cluster = pd.Series(fcluster(linkage(points, "average"), SAME_SHIRT, "distance"), index=colours.index)
    common = frames.reindex(colours.index).groupby(cluster).sum().nlargest(2).index
    return cluster.map(dict(zip(common, ("one", "two"), strict=False))).fillna("other")


def name_teams(tracks: pd.DataFrame, group: pd.Series, pitch=(105.0, 68.0)) -> pd.DataFrame:
    """Team and role per track. Home is the team that stands more to the left, which defends that goal.

    The goalkeeper is whoever stands nearest their own goal, on the pitch: people wait behind
    the goal line too. Nobody is, if the camera shows no one near that goal. The other shirts
    that are left are referees, as is anyone who is mostly outside the lines.
    """
    middle, across = tracks.groupby("track").x.median(), tracks.groupby("track").y.median()
    outside = (middle.abs() > pitch[0] / 2) | (across.abs() > pitch[1] / 2)
    group = group.where(~outside.reindex(group.index), "other")
    side = tracks.assign(group=tracks.track.map(group)).groupby("group").x.mean()
    home = "one" if side["one"] < side["two"] else "two"
    names = {home: "Home", "two" if home == "one" else "one": "Away"}
    result = pd.DataFrame({"team": group.map(names).fillna(""), "role": "player"})
    result.loc[result.team == "", "role"] = "referee"

    lasting = tracks.groupby("track").size()
    inside = ~outside & (across.abs() < 30)  # nor the officials on the touchlines
    lasts = inside & (lasting >= lasting.max() / 10)
    others = [t for t in result.index[result.team == ""] if lasts[t]]
    for team, way in (("Home", -1), ("Away", 1)):
        # The keeper is the last of the team, in a shirt of their own or one like the team's.
        near = middle[[t for t in result.index[result.team == team] if lasts[t]] + others] * way
        if len(near) and near.max() > pitch[0] / 2 - KEEPER_AREA:
            result.loc[near.idxmax()] = [team, "goalkeeper"]
    return result
