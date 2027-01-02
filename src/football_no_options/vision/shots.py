"""Cut a video into shots, and find the ones that show enough of the pitch to follow the players.

Match videos change camera: wide views, close-ups, replays, the crowd. Only a wide view from
above shows where the players stand. Whether a shot is one is decided by the people in it:
enough of them on grass, small in the picture, and seen from high enough. How high the camera is
follows from their sizes: from the ground, people further away get smaller but stand on almost
the same line of the picture. From a stand, their feet are higher in the picture as well.
"""

import subprocess
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.stats import theilslopes

from .detect import detect_frame, tile_starts

CUT = 0.7  # of at most 2: how much the colours must change between two pictures
SMALL = (64, 36)  # pixels: enough to compare colours
SHORTEST = 2.0  # seconds: a shorter shot says too little
EVERY = 2.0  # seconds between looks at a shot
MOST_LOOKS = 15  # for one shot: a long one gets looks further apart

SURE = 0.5
ENOUGH = 6  # people on the grass
LARGEST = 0.22  # of the picture's height: taller people mean a close-up
LOWEST_CAMERA = 4.0  # metres above the pitch
PERSON = 1.8  # metres
LOWEST_PICTURE = 480  # pixels

FPS = 25  # pictures a second in a cut shot
LONGEST = 30.0  # seconds


class VideoError(ValueError):
    """The video cannot be used. The message is meant for the person who chose it."""


@dataclass(frozen=True)
class Video:
    path: Path
    fps: float
    frames: int
    width: int
    height: int


@dataclass(frozen=True)
class Look:
    """What one picture shows."""

    people: int  # on the grass
    size: float  # their middle height, as a part of the picture's height
    camera: float  # metres above the pitch, roughly
    smallest: float  # pixels: a quarter of the people are smaller than this
    frame: int = 0

    @property
    def wide(self) -> bool:
        return self.people >= ENOUGH and self.size <= LARGEST and self.camera >= LOWEST_CAMERA


@dataclass(frozen=True)
class Shot:
    start: int  # first frame
    end: int  # the frame after the last
    looks: tuple[Look, ...] = ()
    wide: bool = False

    @property
    def person(self) -> float:
        """Pixels: how high the smaller players are, in the looks that are wide."""
        return float(np.median([look.smallest for look in self.looks if look.wide] or [0.0]))

    @property
    def verdict(self) -> str:
        if self.wide:
            return "kept"
        seen = [look for look in self.looks if look.people >= ENOUGH]
        if len(seen) * 2 <= len(self.looks):
            return "left out: too few players"
        if np.median([look.size for look in seen]) > LARGEST:
            return "left out: too close"
        if np.median([look.camera for look in seen]) < LOWEST_CAMERA:
            return "left out: the camera is too low"
        return "left out: too short a view from above"


def open_video(path: Path) -> Video:
    import cv2

    reader = cv2.VideoCapture(str(path))
    try:
        ok, picture = reader.read()
        fps, frames = reader.get(cv2.CAP_PROP_FPS), int(reader.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        reader.release()
    if not ok or not fps > 0:
        raise VideoError(f"{Path(path).name} could not be read as a video.")
    height, width = picture.shape[:2]
    if height < LOWEST_PICTURE:
        raise VideoError(
            f"The video is {height} pixels high. At least {LOWEST_PICTURE} are needed to see the players."
        )
    return Video(Path(path), fps, frames, width, height)


def small_pictures(path: Path) -> Iterator[np.ndarray]:
    import cv2

    reader = cv2.VideoCapture(str(path))
    try:
        while True:
            ok, picture = reader.read()
            if not ok:
                return
            yield cv2.resize(picture, SMALL, interpolation=cv2.INTER_AREA)
    finally:
        reader.release()


def find_shots(pictures: Iterator[np.ndarray], fps: float) -> list[Shot]:
    """The stretches between cuts. A cut is a sudden change in which colours the picture has.

    A camera that turns quickly changes where the colours are, but not so much which ones.
    """
    shots, start, before, number = [], 0, None, 0
    for number, picture in enumerate(pictures, 1):
        now = _colours(picture)
        if before is not None and np.abs(now - before).sum() > CUT:
            shots.append(Shot(start, number - 1))
            start = number - 1
        before = now
    shots.append(Shot(start, number))
    return [shot for shot in shots if shot.end - shot.start >= SHORTEST * fps]


def _colours(picture: np.ndarray) -> np.ndarray:
    bins = (picture.reshape(-1, 3) // 32).astype(int) @ [64, 8, 1]
    return np.bincount(bins, minlength=512) / len(bins)


def look_at(picture: np.ndarray, people: np.ndarray) -> Look:
    """Judge an RGB picture by the boxes of its people: rows of (left, top, right, bottom, confidence)."""
    people = people[people[:, 4] >= SURE]
    people = people[[_on_grass(picture, box) for box in people]] if len(people) else people
    if not len(people):
        return Look(0, 0.0, 0.0, 0.0)
    tall, feet = people[:, 3] - people[:, 1], people[:, 3]
    return Look(
        len(people),
        float(np.median(tall) / picture.shape[0]),
        camera_height(tall, feet),
        float(np.quantile(tall, 0.25)),
    )


def camera_height(tall: np.ndarray, feet: np.ndarray) -> float:
    """Metres above the ground, from how people's height in pixels grows towards the bottom of the picture.

    Someone is as many times smaller than the camera is high, as the distance from the horizon
    to their feet is larger than they are. The middle slope, so that a few wrong boxes do not matter.
    """
    if len(tall) < 2 or np.ptp(feet) == 0:
        return 0.0
    growth = theilslopes(tall, feet)[0]
    return float(PERSON / max(growth, 0.01))


def _on_grass(picture: np.ndarray, box: np.ndarray) -> bool:
    """Is most of what is around someone's feet green?"""
    import cv2

    left, _, right, bottom = box[:4]
    wide, high = right - left, box[3] - box[1]
    around = picture[
        max(int(bottom - 0.1 * high), 0) : int(bottom + 0.15 * high) + 1,
        max(int(left - 0.5 * wide), 0) : int(right + 0.5 * wide) + 1,
    ]
    if around.size == 0:
        return False
    hue, strength, _ = cv2.cvtColor(around, cv2.COLOR_RGB2HSV).reshape(-1, 3).T
    return bool(np.mean((hue > 25) & (hue < 90) & (strength > 40)) > 0.5)


def judge(video: Video, shots: list[Shot], find_people: Callable[[np.ndarray], np.ndarray]) -> list[Shot]:
    """Look at each shot every few seconds, and narrow it to its wide part. `find_people` gives the boxes
    of an RGB picture."""
    looks = {}
    for frame, picture in pictures_at(video.path, {f for shot in shots for f in moments(shot, video.fps)}):
        looks[frame] = replace(look_at(picture, find_people(picture)), frame=frame)
    return [
        wide_part(shot, [looks[f] for f in moments(shot, video.fps) if f in looks], video.fps)
        for shot in shots
    ]


def pictures_at(path: Path, wanted: set[int]) -> Iterator[tuple[int, np.ndarray]]:
    """Some frames of a video, in RGB. Reads straight through: jumping is very slow in some files."""
    import cv2

    reader = cv2.VideoCapture(str(path))
    try:
        for number in range(max(wanted, default=-1) + 1):
            if not reader.grab():
                return
            if number in wanted:
                ok, picture = reader.retrieve()
                if ok:
                    yield number, cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)
    finally:
        reader.release()


def moments(shot: Shot, fps: float) -> list[int]:
    """The frames to look at: at least two, spread evenly."""
    length = shot.end - shot.start
    count = int(np.clip(np.ceil(length / fps / EVERY), 2, MOST_LOOKS))
    return [shot.start + int((i + 0.5) * length / count) for i in range(count)]


def wide_part(shot: Shot, looks: list[Look], fps: float) -> Shot:
    """The longest stretch that is a view from above, or the whole shot marked as not wide.

    Shots can blend into each other, or hide behind a graphic, so one shot may hold several views.
    One look that is not wide does not end a stretch: a fast turn blurs the players for a moment.
    """
    wide = [i for i, look in enumerate(looks) if look.wide]
    best = None
    for group in np.split(wide, np.flatnonzero(np.diff(wide) > 2) + 1) if wide else []:
        first, last = int(group[0]), int(group[-1])
        start = shot.start if first == 0 else looks[first].frame
        end = shot.end if last == len(looks) - 1 else looks[last].frame
        if end - start >= SHORTEST * fps and (best is None or end - start > best.end - best.start):
            best = Shot(start, end, tuple(looks[first : last + 1]), wide=True)
    return best or replace(shot, looks=tuple(looks))


def people_finder(video: Video, run) -> Callable[[np.ndarray], np.ndarray]:
    """A quick search for people, with few big tiles: enough to judge a shot. `run` is `detect.detector`'s."""
    size = min(video.width, video.height)
    rows = tuple((top, size) for top in tile_starts(video.height, size))

    def find(picture: np.ndarray) -> np.ndarray:
        found = [row[1:] for row in detect_frame(picture, run, rows=rows) if row[0] == "person"]
        return np.array(found, dtype=float).reshape(-1, 5)

    return find


def cut(video: Video, shot: Shot, output: Path, longest: float = LONGEST) -> int:
    """Save a shot at `FPS` pictures a second, which the tracking expects. Returns how many there are."""
    from imageio_ffmpeg import get_ffmpeg_exe

    output.parent.mkdir(parents=True, exist_ok=True)
    start, length = shot.start / video.fps, min((shot.end - shot.start) / video.fps, longest)
    count = int(length * FPS)
    command = [get_ffmpeg_exe(), "-y", "-v", "error", "-ss", f"{start:.3f}", "-i", str(video.path)]
    command += ["-vf", f"fps={FPS},scale=trunc(iw/2)*2:trunc(ih/2)*2", "-frames:v", str(count)]
    command += [
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-an",
        "-map_metadata",
        "-1",
        str(output),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise VideoError(f"The shot could not be cut from the video: {result.stderr[-300:]}")
    return count
