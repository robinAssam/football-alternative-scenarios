"""Who plays for whom? Decided by shirt colour, over a whole track."""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage

EVERY = 3  # frames between looks at a shirt
SAME_SHIRT = 38.0  # in weighted units. On the sample, same shirts are within 25 and others over 50 apart
COLOUR = ["light", "a", "b", "colourful"]  # Lab, and how far from grey
# Brightness and colourfulness count less: shade changes them more than it changes the hue.
WEIGHTS = np.array([0.4, 1, 1, 0.5])
VOTES = 8  # looks (1 s) before and after a change of shirt
CROSSING = 3.0  # metres: a track can only jump to someone this close
CHANGED = 0.75  # how many more of the looks must say the other team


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
    """The shirt colour of every track, several times a second. The index is that of the box in `tracks`."""
    looks = []
    by_frame = dict(list(tracks.groupby("frame")))
    for frame, picture in pictures:
        if frame % EVERY or frame not in by_frame:
            continue
        for row in by_frame[frame].itertuples():
            colour = shirt_colour(picture, (row.left, row.top, row.right, row.bottom))
            if colour is not None:
                looks.append((row.Index, row.track, frame, *colour))
    return pd.DataFrame(looks, columns=["box", "track", "frame", *COLOUR]).set_index("box")


def track_colours(looks: pd.DataFrame) -> pd.DataFrame:
    """One colour per track: the middle of many looks, so a bad frame does not matter."""
    return looks.groupby("track")[COLOUR].median()


def split_at_shirt_changes(tracks: pd.DataFrame, looks: pd.DataFrame, group: pd.Series) -> pd.DataFrame:
    """Nobody changes shirt, so a track that does has jumped to another person: cut it there.

    A white shirt can look blue for seconds in its own shade. So a change counts only
    if it lasts for `VOTES` looks, and someone within reach who wore the new shirt
    stops wearing it at the same time: when two tracks are mixed up, both change.
    """
    teams = [name for name in ("one", "two") if (group == name).any()]
    if len(teams) < 2:
        return tracks
    middle = track_colours(looks).groupby(group).median().loc[teams].to_numpy() * WEIGHTS
    looks = looks[looks.track.map(group).isin(teams)].sort_values("frame")
    away = np.linalg.norm(looks[COLOUR].to_numpy()[:, None] * WEIGHTS - middle, axis=2)
    looks = looks.assign(second=(away[:, 1] < away[:, 0]).astype(float))  # 1 when it looks like team two
    votes = {track: own.set_index("frame").second for track, own in looks.groupby("track")}

    result, next_track = tracks.copy(), int(tracks.track.max()) + 1
    for track, second in votes.items():
        # The team most of the looks before a moment agree on, against most of those after it.
        before = second.rolling(VOTES).mean()
        after = second[::-1].rolling(VOTES).mean()[::-1].shift(-1)
        change = (after - before).abs().dropna()
        start = -1
        while (rest := change[change.index > start]).size and rest.max() >= CHANGED:
            first = rest[rest >= CHANGED].index[0]
            cut = rest[(rest.index >= first) & (rest.index < first + VOTES * EVERY)].idxmax()
            start = cut + VOTES * EVERY
            if _gave_up(votes, _neighbours(tracks, track, cut), cut, after[cut] > before[cut]):
                result.loc[(tracks.track == track) & (tracks.frame > cut), "track"] = next_track
                next_track += 1
    return result


def _neighbours(tracks: pd.DataFrame, track: int, frame: int) -> list[int]:
    """Tracks that came within `CROSSING` of this one, up to a second before or after a frame."""
    close = tracks[tracks.frame.between(frame - VOTES * EVERY, frame + VOTES * EVERY)]
    own = close[close.track == track][["frame", "x", "y"]]
    both = own.merge(close[close.track != track], on="frame", suffixes=("", "_other"))
    return list(both.track[np.hypot(both.x - both.x_other, both.y - both.y_other) <= CROSSING].unique())


def _gave_up(votes: dict[int, pd.Series], tracks: list[int], frame: int, second: bool) -> bool:
    """Did any of these tracks wear that team's shirt before a frame, and not after it?"""
    for track in tracks:
        own = votes.get(track, pd.Series(dtype=float))
        earlier, later = own.loc[:frame].tail(VOTES), own.loc[frame + 1 :].head(VOTES)
        if len(earlier) and (earlier.mean() > 0.5) == second:
            if later.empty or (later.mean() > 0.5) != second:
                return True
    return False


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

    Among the other shirts, the ones furthest left and right are the goalkeepers.
    The rest are referees, as is anyone who is mostly outside the lines.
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
    inside = across.abs() < 30  # not the officials on the touchlines
    others = [t for t in result.index[result.team == ""] if inside[t] and lasting[t] >= lasting.max() / 10]
    if others:
        for track, team in ((middle[others].idxmin(), "Home"), (middle[others].idxmax(), "Away")):
            if (middle[track] < 0) == (team == "Home"):
                result.loc[track] = [team, "goalkeeper"]
    return result
