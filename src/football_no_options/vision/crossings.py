"""Keep people apart when they cross.

While two people overlap in the picture, a tracker that goes by position can come out
following the wrong one. So nothing is decided there: every track is cut where its person
touches someone, and the clean pieces are joined again by movement and shirt colour
together, for everyone at once.
"""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

TOUCH = 0.6  # share of the smaller box that is covered: from here on, two people touch
APART = 9  # frames: a shorter stretch between two touches is not a piece of its own
SHORT = 2  # frames missing: a longer break is also a cut, as the tracker may have jumped
MAX_GAP = 75  # frames (3 s): the longest break that is joined up
SPEED = 9.0  # metres per second: nobody runs faster for long
SLACK = 2.5  # metres: position error allowed when joining
OTHER_SHIRT = 38.0  # shirt colours further apart than this are different shirts
SHIRT_COST = 8.0  # metres that a difference of `OTHER_SHIRT` counts for
SAME_TRACK = 5.0  # metres that the tracker's own opinion counts for
FORGET = 1.0  # seconds: after a longer touch the tracker's opinion counts for nothing
LEAVE = 10.0  # metres: joins that cost more are not made
LEAVE_WHOLE = 14.0  # the same, once the pieces have grown into people
REACH = 3.0  # metres from a person's path to a box that can be theirs


def separate(people: pd.DataFrame, shirts: pd.DataFrame, fps: float) -> pd.DataFrame:
    """The same boxes, with `track` now one number per person. Boxes that fit nobody are dropped.

    `shirts` has a colour for each box (the same index), scaled so that distances mean something.
    """
    person = pieces(people)
    for leave in (LEAVE, LEAVE_WHOLE):
        seen = shirts.join(person.rename("piece"), how="inner")
        colours = seen[seen.piece >= 0].groupby("piece").median()
        person = person.map(join(people, person, colours, fps, leave)).fillna(-1).astype(int)
    person = give_out(people, person)
    return people.assign(track=person)[person >= 0]


def touching(people: pd.DataFrame) -> pd.Series:
    """Does each box overlap someone else's?"""
    result = pd.Series(False, index=people.index)
    for _, now in people.groupby("frame"):
        left, top, right, bottom = now[["left", "top", "right", "bottom"]].to_numpy().T
        across = np.minimum.outer(right, right) - np.maximum.outer(left, left)
        down = np.minimum.outer(bottom, bottom) - np.maximum.outer(top, top)
        area = (right - left) * (bottom - top)
        shared = across.clip(0) * down.clip(0) / np.minimum.outer(area, area)
        np.fill_diagonal(shared, 0)
        result[now.index] = shared.max(axis=1) >= TOUCH
    return result


def pieces(people: pd.DataFrame) -> pd.Series:
    """A number for each clean stretch of a track, and -1 for the boxes in between."""
    people = people.sort_values(["track", "frame"])
    touch = touching(people)
    new = (people.track != people.track.shift()) | (people.frame.diff() > SHORT) | (touch != touch.shift())
    number = new.cumsum()
    size = number.groupby(number).transform("size")
    return number.where(~touch & (size >= APART), -1).reindex(people.index)


def join(
    people: pd.DataFrame, piece: pd.Series, colours: pd.DataFrame, fps: float, leave: float = LEAVE
) -> dict[int, int]:
    """Which pieces are the same person: {piece: that person's first piece}.

    `colours` is a shirt colour per piece. The whole set of joins with the lowest cost is
    chosen, so two people who go into a crossing are matched to the two who come out.
    """
    clean = people[piece >= 0].assign(piece=piece[piece >= 0])
    runs = {number: own.sort_values("frame") for number, own in clean.groupby("piece")}
    ends = {number: _movement(own.tail(13), fps, last=True) for number, own in runs.items()}
    starts = {number: _movement(own.head(13), fps, last=False) for number, own in runs.items()}
    track = clean.groupby("piece").track.first()
    numbers = sorted(runs, key=lambda n: ends[n][0])
    cost = np.full((len(numbers), len(numbers)), 1e6)
    for i, a in enumerate(numbers):
        for j, b in enumerate(numbers):
            gap = starts[b][0] - ends[a][0]
            same = track[a] == track[b]
            if gap <= 0 or (gap > MAX_GAP and not same):
                continue
            seconds = gap / fps
            if not same and np.hypot(*(starts[b][1] - ends[a][1])) > SLACK + SPEED * seconds:
                continue
            shirts = 0.0
            if a in colours.index and b in colours.index:
                shirts = np.linalg.norm(colours.loc[a] - colours.loc[b]) / OTHER_SHIRT
            if shirts > 1 and not same:
                continue
            # Each runs on for half the gap, at most half a second: they should meet.
            half = min(seconds / 2, 0.5)
            miss = np.hypot(*(ends[a][1] + ends[a][2] * half - starts[b][1] + starts[b][2] * half))
            if same:
                miss = min(miss, SAME_TRACK)  # far away, a few pixels are metres
            trust = SAME_TRACK * max(0, 1 - seconds / FORGET) if same else 0
            cost[i, j] = miss + SHIRT_COST * shirts - trust + min(2 * seconds, leave / 2)
    # Every piece may also be left alone, at a fixed cost.
    size = len(numbers)
    both = np.full((2 * size, 2 * size), 0.0)
    both[:size, :size] = cost
    both[:size, size:] = np.where(np.eye(size) > 0, leave, 1e6)
    both[size:, :size] = np.where(np.eye(size) > 0, leave, 1e6)
    before = {numbers[j]: numbers[i] for i, j in zip(*linear_sum_assignment(both), strict=True)
              if i < size and j < size and cost[i, j] < 1e6}  # fmt: skip
    person = {}
    for number in sorted(numbers, key=lambda n: starts[n][0]):
        person[number] = person[before[number]] if number in before else number
    return person


def give_out(people: pd.DataFrame, person: pd.Series) -> pd.Series:
    """Hand the boxes nobody owns yet (`person` is -1) to the people whose paths lead through them."""
    known = people[person >= 0].assign(person=person[person >= 0])
    paths = {}
    for number, own in known.groupby("person"):
        own = own.drop_duplicates("frame").set_index("frame").sort_index()
        frames = np.arange(own.index.min(), own.index.max() + 1)
        paths[number] = pd.DataFrame({a: np.interp(frames, own.index, own[a]) for a in ("x", "y")}, frames)
    result = person.copy()
    taken = set(zip(known.frame, known.person, strict=True))
    for frame, now in people[person < 0].groupby("frame"):
        free = [n for n, path in paths.items() if frame in path.index and (frame, n) not in taken]
        if not free:
            continue
        spots = np.array([paths[n].loc[frame] for n in free])
        away = np.hypot(now.x.to_numpy()[:, None] - spots[:, 0], now.y.to_numpy()[:, None] - spots[:, 1])
        for i, j in zip(*linear_sum_assignment(np.minimum(away, 2 * REACH)), strict=True):
            if away[i, j] <= REACH:
                result[now.index[i]] = free[j]
    return result


def _movement(run: pd.DataFrame, fps: float, last: bool) -> tuple[int, np.ndarray, np.ndarray]:
    """Frame, place and speed at the end (or start) of a run."""
    row = run.iloc[-1 if last else 0]
    speed = np.zeros(2)
    if len(run) >= 5:
        seconds = run.frame.to_numpy() / fps
        speed = np.array([np.polyfit(seconds, run[axis], 1)[0] for axis in ("x", "y")])
        speed *= min(1, SPEED / max(np.hypot(*speed), 1e-9))
    return int(row.frame), row[["x", "y"]].to_numpy(float), speed
