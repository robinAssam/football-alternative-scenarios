"""Where a camera that turns and zooms is looking, in every picture of one shot.

A single picture often shows too few markings. But the camera stands still, and the pitch
has one size, so a whole shot is solved together: one spot, one pitch, and a direction and
zoom per picture, tied to the next by how the picture moves.

A camera here is a row of seven numbers: log focal length, x, y, z, and pan, tilt and roll
in radians. Pan is to the right, and 0 looks towards +y.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .camera import HALF_LENGTH, HALF_WIDTH, LOOKING_ACROSS
from .markings import LINE_TWINS, LINES, POINT_TWINS, POINTS, resize

VIEW = (960, 540)  # pixels: the size of picture that everything here is measured in
MIDDLE = np.array(VIEW) / 2
ENOUGH = 6  # markings: with fewer, a picture alone does not say where its camera is
FIXED = 5  # pictures with enough markings: with fewer, the camera's spot is only a first guess
TIED = 12  # places that moved along: with fewer, the movement is a guess
LOWEST = np.array([np.log(250), -130, -130, 2, -9, 0, -0.3])
HIGHEST = np.array([np.log(12000), 130, 130, 60, 9, 1.2, 0.3])
STEP = np.array([0.2, 10, 10, 5, 0.2, 0.1, 0.03])
AIM = [0, 4, 5, 6]  # the numbers that change during a shot
TINY = 1e-6  # the step to measure a slope with
SIDES = [(0, -60, 0), (-75, 0, 90), (75, 0, -90), (0, 60, 180)]  # x, y and pan of a first guess

# When to believe the answer. Chosen on thirteen real shots, looking at their pictures.
NEAR = 10  # pixels between a found marking and the same marking in the answer
NEAR_SHARE = 2 / 3
ENOUGH_SHARE = 1 / 4  # of the pictures
LONGEST_GAP = 8  # pictures in a row, about two seconds, without any marking in the right place
CLICKED = (2, 4)  # or this many pictures with this many points marked by hand, whatever the gaps


@dataclass(frozen=True)
class Seen:
    """What was found in the pictures of a shot. The first column is always the picture's number."""

    count: int
    points: np.ndarray  # picture, marking, u, v
    lines: np.ndarray  # picture, marking, u, v, u, v: two places on it
    moves: np.ndarray  # picture, u, v, and where that place is in the next picture
    clicks: np.ndarray  # like points, but marked by hand

    def alone(self, picture: int) -> tuple[np.ndarray, np.ndarray]:
        """The points, with any clicks, and lines of one picture, as if it were the only one."""
        points = np.concatenate([self.points, self.clicks])
        rows = [a[a[:, 0] == picture].copy() for a in (points, self.lines)]
        for row in rows:
            row[:, 0] = 0
        return rows[0], rows[1]

    def markings(self) -> np.ndarray:
        """How many points each picture has."""
        pictures = np.concatenate([self.points, self.clicks])[:, 0].astype(int)
        return np.bincount(pictures, minlength=self.count)


@dataclass(frozen=True)
class Shot:
    cameras: np.ndarray  # a row per picture
    extra: np.ndarray  # metres that the pitch is longer and wider than 105 by 68
    near: float  # share of the found markings that the answer puts in the right place
    sure: bool


def _turns(cameras: np.ndarray) -> np.ndarray:
    pan, tilt, roll = cameras[:, 4:].T
    return Rotation.from_euler("ZXY", np.c_[-pan, -tilt, roll]).as_matrix() @ LOOKING_ACROSS


def _look(cameras: np.ndarray, picture: np.ndarray, places: np.ndarray) -> np.ndarray:
    """Places as the camera of each row's picture sees them: right, down, forward."""
    return np.einsum("ni,nij->nj", places - cameras[picture, 1:4], _turns(cameras)[picture])


def _project(cameras, picture, places) -> tuple[np.ndarray, np.ndarray]:
    """Pixels, and whether each place is in front of the camera: if not, its pixels mean nothing."""
    seen = _look(cameras, picture, places)
    forward = np.maximum(seen[:, 2:], 0.1)
    return seen[:, :2] / forward * np.exp(cameras[picture, :1]) + MIDDLE, seen[:, 2] > 0.1


def to_pixels(cameras: np.ndarray, picture: np.ndarray, places: np.ndarray) -> np.ndarray:
    """Not a number for places behind the camera."""
    pixels, in_front = _project(cameras, picture, places)
    return np.where(in_front[:, None], pixels, np.nan)


def _point_misses(cameras, points, extra) -> np.ndarray:
    picture, marking = points[:, :2].astype(int).T
    return _project(cameras, picture, resize(POINTS, extra)[marking])[0] - points[:, 2:]


def _either_end(misses, twins):
    """`misses`, but a marking may also be its twin at the other end, which the models mix up."""

    def smallest(cameras, rows, extra) -> np.ndarray:
        other = rows.copy()
        other[:, 1] = twins[rows[:, 1].astype(int)]
        as_named, as_twin = misses(cameras, rows, extra), misses(cameras, other, extra)
        closer = np.linalg.norm(as_twin, axis=1) < np.linalg.norm(as_named, axis=1)
        return np.where(closer[:, None], as_twin, as_named)

    return smallest


def _line_misses(cameras, lines, extra) -> np.ndarray:
    """How far each place found on a line is from that line. Its ends may be out of the picture."""
    picture, marking = lines[:, :2].astype(int).T
    ends = resize(LINES, extra)[marking]
    across = np.cross(_look(cameras, picture, ends[:, 0]), _look(cameras, picture, ends[:, 1]))
    across /= np.maximum(np.hypot(across[:, 0], across[:, 1]), 1e-9)[:, None]
    places = lines[:, 2:].reshape(-1, 2, 2) - MIDDLE
    return np.einsum("nki,ni->nk", places, across[:, :2]) + across[:, 2:] * np.exp(cameras[picture, :1])


_found_points = _either_end(_point_misses, POINT_TWINS)
_found_lines = _either_end(_line_misses, LINE_TWINS)


def _move_misses(cameras, moves) -> np.ndarray:
    picture = moves[:, 0].astype(int)
    turns, focal = _turns(cameras), np.exp(cameras[:, :1])
    rays = np.c_[(moves[:, 1:3] - MIDDLE) / focal[picture], np.ones(len(moves))]
    rays = np.einsum("ni,nji,njk->nk", rays, turns[picture], turns[picture + 1])
    return rays[:, :2] / np.maximum(rays[:, 2:], 0.1) * focal[picture + 1] + MIDDLE - moves[:, 3:]


def solve_alone(points, lines, spot=None, start=None) -> np.ndarray | None:
    """The camera behind one picture, or nothing when too little was found in it."""
    if len(points) + len(lines) < 3:
        return None
    if start is not None:
        starts = [start]
    else:
        starts = [
            np.array(
                [np.log(focal), *((x, y, 15) if spot is None else spot), np.radians(pan + side), 0.25, 0]
            )
            for x, y, side in SIDES
            for pan in (-30, 0, 30)
            for focal in (900, 2200)
        ]
    free = np.arange(7) if spot is None else np.array(AIM)
    usual = np.array([1.0, 60, 60, 15, np.inf, np.inf, 0.05]) / 0.7
    normal = np.array([np.log(1300), 0, 0, 15, 0, 0, 0])
    checked = [0, 1, 2, 3, 6] if spot is None else [0, 6]
    no_extra = np.zeros(2)

    def run(first, tries):
        def whole(numbers):
            camera = first.copy()
            camera[free] = numbers
            return camera

        def misses(numbers):
            return several(numbers[None])[0]

        def several(trials):
            """A row of misses for each row of numbers."""
            cameras = np.tile(first, (len(trials), 1))
            cameras[:, free] = trials
            found = []
            for part, rows in ((_found_points, points), (_found_lines, lines)):
                rows = np.tile(rows, (len(trials), 1))
                rows[:, 0] = np.repeat(np.arange(len(trials)), len(rows) // len(trials))
                found.append(part(cameras, rows, no_extra).reshape(len(trials), -1) / 4)
            return np.hstack([*found, ((cameras - normal) / usual)[:, checked]])

        def slopes(numbers):  # all at once: one by one is several times slower
            all_misses = several(np.vstack([numbers, numbers + np.eye(len(numbers)) * TINY]))
            return (all_misses[1:] - all_misses[0]).T / TINY

        low, high = LOWEST[free], HIGHEST[free]
        # cauchy: a marking given the wrong name must not bend the answer.
        result = least_squares(
            misses,
            np.clip(first[free], low + 1e-6, high - 1e-6),
            slopes,
            bounds=(low, high),
            x_scale=STEP[free],
            loss="cauchy",
            f_scale=1.5,
            max_nfev=tries,
        )
        return result.cost, whole(result.x)

    if len(starts) > 1:  # a short try of each, then only the best
        starts = [camera for _, camera in sorted((run(s, 12) for s in starts), key=lambda r: r[0])[:5]]
    best = min((run(s, 60) for s in starts), key=lambda r: r[0])[1]
    if spot is not None:
        return best
    return min(best, _other_end(best), key=lambda camera: _doubt(camera, points, lines))


def _other_end(camera: np.ndarray) -> np.ndarray:
    """The camera that sees the same picture from the other end of the pitch."""
    turned = camera * [1, -1, -1, 1, 1, 1, 1]
    turned[4] += np.pi
    return turned


def _doubt(camera: np.ndarray, points: np.ndarray, lines: np.ndarray) -> float:
    """How badly a camera explains one picture. A camera at the other end fits as well, but for the names.

    Most names are right, so they count too.
    """
    camera, no_extra = camera[None], np.zeros(2)
    found = [_found_points(camera, points, no_extra), _found_lines(camera, lines, no_extra)]
    found += [_point_misses(camera, points, no_extra), _line_misses(camera, lines, no_extra)]
    return float(np.log1p((np.concatenate(found) / 6) ** 2).sum())


def _each(seen: Seen, pictures, spot=None) -> dict[int, np.ndarray]:
    """The cameras of some pictures, each solved alone. Those with too little in them are left out."""
    cameras = {i: solve_alone(*seen.alone(i), spot) for i in pictures}
    cameras = {i: camera for i, camera in cameras.items() if camera is not None}
    # One direction can be written as angles a full turn apart. Write all near the middle one.
    pans = [camera[4] for camera in cameras.values()]
    middle = np.arctan2(np.median(np.sin(pans)), np.median(np.cos(pans))) if pans else 0
    for camera in cameras.values():
        camera[4] += 2 * np.pi * np.round((middle - camera[4]) / (2 * np.pi))
    return cameras


def _best_spot(seen: Seen, cameras: dict[int, np.ndarray]) -> np.ndarray:
    """The spot that explains the pictures best. Between two rival guesses, their middle would be neither."""
    some = [list(cameras)[i] for i in np.unique(np.linspace(0, len(cameras) - 1, 8).round().astype(int))]
    spots = [np.median([camera[1:4] for camera in cameras.values()], axis=0)]
    spots += [cameras[i][1:4] for i in some]

    def cost(spot):
        total = 0
        for i in some:
            points, lines = seen.alone(i)
            starts = [np.r_[c[0], spot, c[4:]] for c in (cameras[i], _other_end(cameras[i]))]
            start = min(starts, key=lambda camera: _doubt(camera, points, lines))
            total += _doubt(solve_alone(points, lines, spot, start), points, lines)
        return total

    return min(spots, key=cost)


def solve_shot(seen: Seen) -> Shot | None:
    """Every picture's camera, or nothing when the shot shows too few markings."""
    every = range(seen.count)
    good = [i for i in every if seen.markings()[i] >= ENOUGH]
    alone = _each(seen, good or every)
    if not alone:
        return None
    spot = _best_spot(seen, alone)
    shared = _each(seen, alone, spot)
    cameras, extra = _together(seen, shared, spot, len(good) >= FIXED)
    return Shot(cameras, extra, *_judge(seen, cameras, extra))


def _judge(seen: Seen, cameras: np.ndarray, extra: np.ndarray) -> tuple[float, bool]:
    points = np.concatenate([seen.points, seen.clicks])
    misses = [_found_points(cameras, seen.points, extra), _point_misses(cameras, seen.clicks, extra)]
    misses = np.linalg.norm(np.concatenate(misses), axis=1)
    near = float((misses < NEAR).mean()) if len(points) else 0.0
    by_hand = np.bincount(seen.clicks[:, 0].astype(int), minlength=seen.count)
    pictures, clicks = CLICKED
    right = np.unique(points[misses < NEAR, 0])
    gap = np.diff(np.r_[-1, right, seen.count]).max() - 1  # an average would hide a stretch that is a guess
    found = (seen.markings() >= ENOUGH).mean() >= ENOUGH_SHARE and gap <= LONGEST_GAP
    return near, bool(near >= NEAR_SHARE and (found or (by_hand >= clicks).sum() >= pictures))


def _together(seen: Seen, first: dict, spot: np.ndarray, sure_spot: bool) -> tuple[np.ndarray, np.ndarray]:
    """All pictures at once. The unknowns are four numbers per picture, the spot, and the pitch's size."""
    n, pictures = seen.count, sorted(first)
    aims = np.array([first[i][AIM] for i in pictures])
    aims = np.column_stack([np.interp(np.arange(n), pictures, column) for column in aims.T])
    tied = np.bincount(seen.moves[:, 0].astype(int), minlength=n)[: n - 1, None] >= TIED
    change = np.where(tied, [0.02, 0.03, 0.015, 0.005], [0.1, 0.15, 0.05, 0.01]) / 0.3
    # Held too tightly, a wrong first spot is made up for by a wrong length of the pitch.
    spot_range = [5, 5, 3] if sure_spot else [25, 25, 10]

    def squash(misses, most):  # a wrong point can only pull so hard
        return np.sign(misses) * most * np.sqrt(np.log1p((misses / most) ** 2))

    def whole(numbers):
        aims = numbers[:-5].reshape(n, 4)
        return np.c_[aims[:, :1], np.tile(numbers[-5:-2], (n, 1)), aims[:, 1:]], numbers[-2:]

    def misses(numbers):
        cameras, extra = whole(numbers)
        parts = [
            squash(_found_points(cameras, seen.points, extra) / 4, 2),
            squash(_found_lines(cameras, seen.lines, extra) / 4, 2),
            squash(_point_misses(cameras, seen.clicks, extra) / 1.5, 6),
            squash(_move_misses(cameras, seen.moves) / 1.5, 3),
            np.c_[cameras[:, 6] / 0.1, (cameras[:, 0] - np.log(1300)) / 3],
            np.diff(cameras[:, AIM], axis=0) / change,
            (numbers[-5:-2] - spot) / spot_range,
            extra,  # hold on to 105 by 68 unless markings far apart say otherwise
        ]
        return np.concatenate([part.ravel() for part in parts])

    # Which picture each miss belongs to, and the next one where it depends on that too.
    own = [np.repeat(a[:, 0].astype(int), 2) for a in (seen.points, seen.lines, seen.clicks, seen.moves)]
    own += [np.repeat(np.arange(n), 2), np.repeat(np.arange(n - 1), 4)]
    later = [part + 1 if k in (3, 5) else part for k, part in enumerate(own)]
    own, later = np.concatenate(own), np.concatenate(later)

    def slopes(numbers):
        """Every second picture is moved at once: no miss depends on two of those."""
        before, rows = misses(numbers), np.arange(len(own))
        result = np.zeros((len(before), len(numbers)))
        for odd in (0, 1):
            picture = np.where(own % 2 == odd, own, later)
            for k in range(4):
                moved = numbers.copy()
                moved[4 * odd + k : 4 * n : 8] += TINY
                part = (misses(moved) - before)[: len(own)] / TINY
                touched = picture % 2 == odd
                result[rows[touched], 4 * picture[touched] + k] = part[touched]
        for k in range(4 * n, 4 * n + 5):
            moved = numbers.copy()
            moved[k] += TINY
            result[:, k] = (misses(moved) - before) / TINY
        return result

    low = np.r_[np.tile(LOWEST[AIM], n), LOWEST[1:4], -15, -20]
    high = np.r_[np.tile(HIGHEST[AIM], n), HIGHEST[1:4], 15, 12]
    result = least_squares(
        misses,
        np.clip(np.r_[aims.ravel(), spot, 0, 0], low + 1e-6, high - 1e-6),
        slopes,
        bounds=(low, high),
        x_scale=np.r_[np.tile([0.1, 0.05, 0.03, 0.01], n), 1, 1, 1, 2, 2],
        max_nfev=200,
    )
    return whole(result.x)


@dataclass(frozen=True)
class TurningCamera:
    """The answer for a video: its camera in every frame."""

    cameras: np.ndarray  # a row per frame
    extra: np.ndarray
    width: int  # of the video's pictures
    height: int
    sure: bool

    @classmethod
    def between(cls, shot: Shot, frames: list[int], width: int, height: int) -> "TurningCamera":
        """From the cameras of some frames to all of them, up to the last."""
        every = np.arange(frames[-1] + 1)
        cameras = np.column_stack([np.interp(every, frames, column) for column in shot.cameras.T])
        return cls(cameras, shot.extra, width, height, shot.sure)

    @property
    def pitch(self) -> tuple[float, float]:
        """Its length and width in metres."""
        return 2 * HALF_LENGTH + float(self.extra[0]), 2 * HALF_WIDTH + float(self.extra[1])

    def to_pitch(self, pixels: np.ndarray, frames: np.ndarray) -> np.ndarray:
        """Metres on flat ground for (n, 2) pixels of the video. Not a number at or above the horizon."""
        pixels, cameras = np.asarray(pixels, dtype=float), self.cameras[frames]
        across = (pixels - np.array([self.width, self.height]) / 2) * view_scale(self.width, self.height)
        rays = np.c_[across / np.exp(cameras[:, :1]), np.ones(len(pixels))]
        rays = np.einsum("ni,nji->nj", rays, _turns(cameras))
        down = np.where(rays[:, 2] < -1e-4, rays[:, 2], np.nan)
        return cameras[:, 1:3] - rays[:, :2] * (cameras[:, 3] / down)[:, None]

    def save(self, path: Path) -> None:
        details = {
            "sure": self.sure,
            "pitch": [round(side, 2) for side in self.pitch],
            "width": self.width,
            "height": self.height,
            "spot": self.cameras[0, 1:4].round(3).tolist(),
            "frames": self.cameras[:, AIM].round(6).tolist(),  # log focal length, pan, tilt, roll
        }
        path.write_text(json.dumps(details) + "\n", encoding="utf-8", newline="\n")

    @classmethod
    def load(cls, path: Path) -> "TurningCamera":
        details = json.loads(Path(path).read_text(encoding="utf-8"))
        aims = np.array(details["frames"])
        cameras = np.c_[aims[:, :1], np.tile(details["spot"], (len(aims), 1)), aims[:, 1:]]
        extra = np.array(details["pitch"]) - [2 * HALF_LENGTH, 2 * HALF_WIDTH]
        return cls(cameras, extra, details["width"], details["height"], details["sure"])


def view_scale(width: int, height: int) -> float:
    """How much a picture shrinks to fit in `VIEW`, around its middle."""
    return min(VIEW[0] / width, VIEW[1] / height)
