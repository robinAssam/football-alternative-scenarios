"""Follow each person from frame to frame, and find the ball."""

import numpy as np
import pandas as pd

from .camera import Camera

MARGIN = 1.5  # metres outside the lines that still count as on the pitch
CERTAIN = 0.5  # a new track needs a detection this confident
MAX_GAP = 75  # frames (3 s): the longest break in a track that is joined up
SPEED = 9.0  # metres per second: nobody runs faster for long
SLACK = 2.0  # metres: position error allowed when joining

HIDDEN = 0.7  # less of a person than this in the box, with someone in front: their feet are hidden
BUILD = 0.1  # a person's height is taken to be within 10% of the average

BALL_CONFIDENCE = 0.1
STILL = 8  # pixels: a ball that moves less than this is lying still
BALL_SPEED = 35.0  # metres per second
BALL_MISS = 0.6  # cost of leaving the ball out of a frame, in units of confidence


def locate(detections: pd.DataFrame, camera: Camera, pitch=(105.0, 68.0)) -> pd.DataFrame:
    """Add metres, from the bottom centre of each box, and keep what is on the pitch."""
    feet = np.c_[(detections.left + detections.right) / 2, detections.bottom]
    x, y = camera.to_pitch(feet).T
    table = detections.assign(x=x, y=y)
    return table[(table.x.abs() <= pitch[0] / 2 + MARGIN) & (table.y.abs() <= pitch[1] / 2 + MARGIN)]


def follow(people: pd.DataFrame, fps: float, tracker=None) -> pd.DataFrame:
    """Add `track`: a number per person, from ByteTrack. Boxes it cannot place are dropped."""
    import supervision as sv
    from trackers import ByteTrackTracker

    tracker = tracker or ByteTrackTracker(
        frame_rate=fps,
        track_activation_threshold=CERTAIN,
        high_conf_det_threshold=CERTAIN,
        minimum_consecutive_frames=1,
    )
    parts = []
    first = int(people.frame.min())
    # A track is reported from its second frame on, so the first frame is shown twice.
    for frame in [first, *range(first, int(people.frame.max()) + 1)]:
        rows = people[people.frame == frame]
        found = tracker.update(
            sv.Detections(
                xyxy=rows[["left", "top", "right", "bottom"]].to_numpy(float).reshape(-1, 4),
                confidence=rows.confidence.to_numpy(float),
                class_id=np.zeros(len(rows), dtype=int),
                data={"row": rows.index.to_numpy()},  # the tracker may change the order
            )
        )
        if len(found) and found.tracker_id is not None:
            parts.append(pd.DataFrame({"row": found.data["row"], "track": found.tracker_id}))
    tracks = pd.concat(parts)
    tracks = tracks[tracks.track >= 0].drop_duplicates("row", keep="last").set_index("row")
    return people.join(tracks, how="inner")


def join_tracks(tracks: pd.DataFrame, group: pd.Series, fps: float, max_gap: int = MAX_GAP) -> dict[int, int]:
    """Which broken tracks are the same person: {track: first track of that person}.

    A track may continue another of the same group (shirt colour) that ended
    shortly before, if a person could have covered the distance. The best fits
    are joined first.
    """
    ends = tracks.sort_values("frame").groupby("track").agg(
        first=("frame", "first"), last=("frame", "last"),
        x0=("x", "first"), y0=("y", "first"), x1=("x", "last"), y1=("y", "last"),
    )  # fmt: skip
    speed = {t: _end_velocity(rows, fps) for t, rows in tracks.groupby("track")}
    options = []
    for a in ends.itertuples():
        for b in ends.itertuples():
            gap = b.first - a.last
            if not 0 < gap <= max_gap or group[a.Index] != group[b.Index]:
                continue
            seconds = gap / fps
            away = np.hypot(b.x0 - a.x1, b.y0 - a.y1)
            if away > SLACK + SPEED * seconds:
                continue
            coast = min(seconds, 1.0)  # running on in the same direction, for a second at most
            guess = np.array([a.x1, a.y1]) + speed[a.Index] * coast
            options.append((np.hypot(*(guess - [b.x0, b.y0])) + 2 * seconds, a.Index, b.Index))
    after, before = {}, {}
    for _, a, b in sorted(options):
        if a not in after and b not in before:
            after[a], before[b] = b, a
    person = {}
    for track in ends.index[np.argsort(ends["first"].to_numpy())]:
        person[track] = person[before[track]] if track in before else track
    return person


def _end_velocity(rows: pd.DataFrame, fps: float, frames: int = 13) -> np.ndarray:
    """Metres per second over the last half second of a track."""
    last = rows.sort_values("frame").tail(frames)
    if len(last) < 5:
        return np.zeros(2)
    seconds = last.frame.to_numpy() / fps
    return np.array([np.polyfit(seconds, last[axis], 1)[0] for axis in ("x", "y")])


def find_hidden_feet(people: pd.DataFrame, camera: Camera) -> pd.DataFrame:
    """Add `foot`: the row of pixels where each person stands, and move those whose legs were hidden.

    When someone runs in front, the box ends at the waist, and the person would seem
    to stand metres further away. Their height is known from the rest of the track, so
    the feet are placed that far below the head instead.
    """
    people = people.assign(foot=people.bottom)
    middle = ((people.left + people.right) / 2).to_numpy()
    top = people.top.to_numpy()

    def distance(foot):
        spots = camera.to_pitch(np.c_[middle, foot])
        return spots, np.hypot(spots[:, 0] - camera.x, spots[:, 1] - camera.y)

    # Height in pixels times distance is nearly constant for one person.
    size = pd.Series((people.bottom.to_numpy() - top) * distance(people.bottom.to_numpy())[1], people.index)
    own = size.groupby(people.track).median()
    own = own.clip(own.median() * (1 - BUILD), own.median() * (1 + BUILD))
    size = people.track.map(own).to_numpy()
    foot = people.bottom.to_numpy(float)
    for _ in range(20):  # the height depends on the distance, which depends on the feet
        foot = top + size / distance(foot)[1]

    short = (people.bottom.to_numpy() - top) < HIDDEN * (foot - top)
    hidden = short & _covered(people)
    spots = distance(foot)[0]
    people.loc[hidden, "foot"] = foot[hidden]
    people.loc[hidden, "x"], people.loc[hidden, "y"] = spots[hidden].T
    return people


def _covered(people: pd.DataFrame) -> np.ndarray:
    """Is the bottom of each box inside the box of someone nearer the camera?"""
    result = pd.Series(False, index=people.index)
    for _, now in people.groupby("frame"):
        left, right, top, bottom = (now[c].to_numpy()[:, None] for c in ("left", "right", "top", "bottom"))
        across = np.minimum(right, right.T) - np.maximum(left, left.T)
        in_front = (bottom.T > bottom) & (top.T < bottom) & (across > 0.25 * (right - left))
        result[now.index] = in_front.any(axis=1)
    return result.to_numpy()


def lying_still(balls: pd.DataFrame) -> pd.Series:
    """True for a spare ball: seen at one spot in the picture for seconds, unlike the ball in play."""
    spots = (balls[["left", "top"]] / STILL).round()
    counts = balls.assign(u=spots.left, v=spots.top).groupby(["u", "v"]).frame.transform("nunique")
    return counts > MAX_GAP


def find_ball(balls: pd.DataFrame, fps: float) -> pd.DataFrame:
    """The most believable path through the ball detections, at most one per frame.

    Other balls lie beside the pitch and shoes look like balls. The path with the
    most confidence is chosen, among those a ball could have travelled.
    """
    balls = balls[(balls.confidence >= BALL_CONFIDENCE) & ~lying_still(balls)]
    balls = balls.sort_values("frame").reset_index(drop=True)
    if balls.empty:
        return balls
    frame, x, y = (balls[c].to_numpy(float) for c in ("frame", "x", "y"))
    score, previous = balls.confidence.to_numpy(float).copy(), np.full(len(balls), -1)
    for i in range(len(balls)):
        gap = frame[i] - frame
        near = (gap > 0) & (gap <= MAX_GAP)
        near &= np.hypot(x - x[i], y - y[i]) <= SLACK + BALL_SPEED * gap / fps
        if near.any():
            candidates = np.where(near, score - BALL_MISS * (gap - 1) / 10, -np.inf)
            best = int(np.argmax(candidates))
            if candidates[best] > 0:
                score[i] += candidates[best]
                previous[i] = best
    path, i = [], int(np.argmax(score))
    while i >= 0:
        path.append(i)
        i = previous[i]
    return balls.loc[path[::-1]].reset_index(drop=True)
