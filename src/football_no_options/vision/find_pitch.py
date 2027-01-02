"""Find the pitch in a shot from a camera that turns and zooms.

Two models by the authors of PnLCalib find marked points and lines in some of the pictures.
The movement in between is followed from one picture to the next. `turning.py` turns all of
it into a camera for every frame.
"""

from pathlib import Path

import cv2
import numpy as np

from .detect import open_session
from .markings import LINES, POINTS, outline
from .shots import pictures_at
from .turning import MIDDLE, TIED, VIEW, Seen, TurningCamera, solve_shot, to_pixels, view_scale

MODELS = Path("data/models/pitch")  # points.onnx and lines.onnx
POINT_SURE, LINE_SURE = 0.3434, 0.7867  # the authors' own limits
EVERY = 6  # frames between pictures the models look at: they are slow
FOLLOWED = 2  # frames between pictures the movement is followed through


def find_pitch(video: Path, count: int, run, clicks: np.ndarray, tell=print) -> TurningCamera | None:
    """The camera of every frame, or nothing.

    `run` is `pitch_models`'. `clicks` are rows of frame, marking, u, v, in the video's pixels.
    """
    looked = sorted({*range(0, count, EVERY), count - 1, *clicks[:, 0].astype(int)})
    pictures, grey, points, lines = {}, {}, [], []
    for frame, picture in pictures_at(video, {*range(0, count, FOLLOWED), *looked}):
        height, width = picture.shape[:2]
        small = fit_view(picture)
        grey[frame] = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        if frame in looked:
            number = looked.index(frame)
            found = run(small)
            points += [(number, *row) for row in found[0]]
            lines += [(number, *row) for row in found[1]]
            pictures[frame] = grey[frame]
            tell(f"{number + 1} of {len(looked)}: {len(found[0])} points", end="\r")
    marked = clicks.astype(float).reshape(-1, 4)
    marked[:, 0] = np.searchsorted(looked, marked[:, 0])
    marked[:, 2:] = (marked[:, 2:] - np.array([width, height]) / 2) * view_scale(width, height) + MIDDLE
    seen = Seen(
        len(looked),
        np.array(points, dtype=float).reshape(-1, 4),
        np.array(lines, dtype=float).reshape(-1, 6),
        movement(grey, looked, still_parts(list(pictures.values()))),
        marked,
    )
    shot = solve_shot(seen)
    return shot and TurningCamera.between(shot, looked, width, height)


def fit_view(picture: np.ndarray) -> np.ndarray:
    """The picture in the size the models know, with black beside it if its shape is different."""
    height, width = picture.shape[:2]
    scale = view_scale(width, height)
    small = cv2.resize(picture, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    left, top = (VIEW[0] - small.shape[1]) // 2, (VIEW[1] - small.shape[0]) // 2
    right, bottom = VIEW[0] - small.shape[1] - left, VIEW[1] - small.shape[0] - top
    return cv2.copyMakeBorder(small, top, bottom, left, right, cv2.BORDER_CONSTANT)


def pitch_models(threads: int, folder: Path = MODELS):
    """A function from an RGB picture of size `VIEW` to the points (marking, u, v) and lines
    (marking, u, v, u, v) that are in it."""
    sessions = [open_session(folder / name, threads) for name in ("points.onnx", "lines.onnx")]

    def run(picture: np.ndarray):
        image = picture.transpose(2, 0, 1)[None].astype(np.float32) / 255
        points, lines = (session.run(None, {"image": image})[0][0] for session in sessions)
        found_points, found_lines = [], []
        for marking in range(len(POINTS)):
            ((u, v, chance),) = _peaks(points[marking], 1)
            if chance > POINT_SURE:
                found_points.append((marking, u, v))
        for marking in range(len(LINES)):
            (u, v, chance), (u2, v2, chance2) = _peaks(lines[marking], 2)
            if min(chance, chance2) > LINE_SURE:
                found_lines.append((marking, u, v, u2, v2))
        return found_points, found_lines

    return run


def _peaks(chances: np.ndarray, count: int) -> list[tuple[float, float, float]]:
    """The surest places in a map of half the picture's size, a few pixels apart."""
    chances, peaks = chances.copy(), []
    for _ in range(count):
        v, u = np.unravel_index(chances.argmax(), chances.shape)
        peaks.append((2.0 * u, 2.0 * v, float(chances[v, u])))
        chances[max(0, v - 3) : v + 4, max(0, u - 3) : u + 4] = 0
    return peaks


def still_parts(pictures: list[np.ndarray]) -> np.ndarray | None:
    """Where to look for movement: not at a scoreboard, which stays put while the picture moves."""
    stack = np.stack(pictures[::2]).astype(np.float32)
    edges = cv2.morphologyEx(stack.mean(axis=0), cv2.MORPH_GRADIENT, np.ones((3, 3)))
    still = ((stack.std(axis=0) < 5) & (edges > 25)).astype(np.uint8)
    still = cv2.dilate(cv2.morphologyEx(still, cv2.MORPH_CLOSE, np.ones((25, 25))), np.ones((15, 15)))
    return None if still.mean() > 0.3 else (1 - still) * 255  # so much is still: so is the camera


def movement(grey: dict[int, np.ndarray], looked: list[int], mask: np.ndarray | None) -> np.ndarray:
    """Places in each looked-at picture, and where they are in the next, as rows for `Seen.moves`.

    Small steps are multiplied together: in a fast turn, far apart pictures share too little.
    """
    frames = sorted(grey)
    steps = {b: _step(grey[a], grey[b], mask) for a, b in zip(frames, frames[1:], strict=False)}
    places = np.array([(u, v, 1) for u in range(60, VIEW[0], 120) for v in range(60, VIEW[1], 70)], float)
    rows = []
    for number, (a, b) in enumerate(zip(looked, looked[1:], strict=False)):
        whole = np.eye(3)
        for frame in frames[frames.index(a) + 1 : frames.index(b) + 1]:
            whole = None if whole is None or steps[frame] is None else steps[frame] @ whole
        if whole is None:
            continue
        moved = places @ whole.T
        moved = moved[:, :2] / moved[:, 2:]
        inside = ((moved > 0) & (moved < VIEW)).all(axis=1)
        rows.append(np.c_[np.full(inside.sum(), number), places[inside, :2], moved[inside]])
    return np.concatenate(rows) if rows else np.zeros((0, 5))


def _step(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None) -> np.ndarray | None:
    """How the picture moves from `a` to `b`, from what does not move itself, or nothing if unclear."""
    before = cv2.goodFeaturesToTrack(a, 1200, 0.004, 7, mask=mask)
    if before is None:
        return None
    options = {"winSize": (25, 25), "maxLevel": 5}
    after, found, _ = cv2.calcOpticalFlowPyrLK(a, b, before, None, **options)
    back, found_back, _ = cv2.calcOpticalFlowPyrLK(b, a, after, None, **options)
    good = (found & found_back).ravel().astype(bool) & (np.abs(before - back).max(axis=(1, 2)) < 1)
    if good.sum() < TIED:
        return None
    step, agree = cv2.findHomography(before[good], after[good], cv2.RANSAC, 1.5)
    if step is None or agree.sum() < TIED or agree.mean() < 0.3:  # a cut, or too blurred
        return None
    return step


def draw(picture: np.ndarray, camera: TurningCamera, frame: int) -> np.ndarray:
    """An RGB picture in the size of `VIEW` with the found pitch on it in red, to check by eye."""
    picture = fit_view(picture)
    for line in outline(camera.extra):
        pixels = to_pixels(camera.cameras, np.full(len(line), frame), line)
        for a, b in zip(pixels, pixels[1:], strict=False):
            if np.abs([a, b]).max() < 5000:  # also leaves out what is behind the camera
                ends = [tuple(int(n * 8) for n in end) for end in (a, b)]  # in eighths of a pixel
                cv2.line(picture, *ends, (255, 0, 0), 1, cv2.LINE_AA, 3)
    return picture
