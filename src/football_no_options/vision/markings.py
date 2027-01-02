"""The pitch markings that the pitch models know, in metres from the centre spot.

The numbering is the models' own: point 0 is their first point. The tables are for a pitch
of 105 by 68. On other pitches the boxes, arcs and circle keep their size and move along.
"""

import numpy as np

from .camera import HALF_LENGTH, HALF_WIDTH

CIRCLE = 9.15  # metres: also how far the arcs are from the penalty spots
CROSSBAR = 2.44
# Metres from the far left corner, along and then towards the camera.
_POINTS = """
0 0, 52.5 0, 105 0, 0 13.84, 16.5 13.84, 88.5 13.84, 105 13.84, 0 24.84, 5.5 24.84, 99.5 24.84,
105 24.84, 0 30.34, 0 30.34, 105 30.34, 105 30.34, 0 37.66, 0 37.66, 105 37.66, 105 37.66, 0 43.16,
5.5 43.16, 99.5 43.16, 105 43.16, 0 54.16, 16.5 54.16, 88.5 54.16, 105 54.16, 0 68, 52.5 68, 105 68,
16.5 26.68, 52.5 24.85, 88.5 26.68, 16.5 41.31, 52.5 43.15, 88.5 41.31, 19.99 32.29, 43.68 31.53,
61.31 31.53, 85 32.29, 19.99 35.7, 43.68 36.46, 61.31 36.46, 85 35.7, 11 34, 16.5 34, 20.15 34,
46.03 27.53, 58.97 27.53, 43.35 34, 52.5 34, 61.5 34, 46.03 40.47, 58.97 40.47, 84.85 34, 88.5 34, 94 34
"""
ON_CROSSBAR = [11, 14, 15, 18]  # where the posts meet it
_LINES = """
0 54.16 16.5 54.16, 16.5 13.84 16.5 54.16, 16.5 13.84 0 13.84, 88.5 54.16 105 54.16,
88.5 13.84 88.5 54.16, 88.5 13.84 105 13.84, 0 37.66 0 30.34, 0 37.66 0 37.66, 0 30.34 0 30.34,
105 37.66 105 30.34, 105 30.34 105 30.34, 105 37.66 105 37.66, 52.5 0 52.5 68, 0 68 105 68, 0 0 0 68,
105 0 105 68, 0 0 105 0, 0 43.16 5.5 43.16, 5.5 43.16 5.5 24.84, 5.5 24.84 0 24.84,
99.5 43.16 105 43.16, 99.5 43.16 99.5 24.84, 99.5 24.84 105 24.84
"""
_CROSSBARS, _POSTS = [6, 9], [7, 8, 10, 11]


def _table(text: str) -> np.ndarray:
    return np.array([[float(n) for n in row.split()] for row in text.split(",")])


def _place(corner: np.ndarray, height: np.ndarray) -> np.ndarray:
    return np.stack([corner[..., 0] - HALF_LENGTH, HALF_WIDTH - corner[..., 1], height], axis=-1)


POINTS = _place(_table(_POINTS), np.where(np.isin(np.arange(57), ON_CROSSBAR), CROSSBAR, 0.0))
_heights = np.zeros((23, 2))
_heights[_CROSSBARS] = _heights[_POSTS, 1] = CROSSBAR
LINES = _place(_table(_LINES).reshape(-1, 2, 2), _heights)  # both ends of each

# From any side, one end of a pitch looks like the other. The same marking at the other end:
_TURNED = np.array([-1, -1, 1])
POINT_TWINS = np.array([np.linalg.norm(POINTS - point * _TURNED, axis=1).argmin() for point in POINTS])
LINE_TWINS = np.array(
    [np.linalg.norm(LINES.mean(axis=1) - line.mean(axis=0) * _TURNED, axis=1).argmin() for line in LINES]
)


def resize(places: np.ndarray, extra: np.ndarray) -> np.ndarray:
    """The same markings on a pitch that is `extra` metres longer and wider."""
    x, y, z = np.moveaxis(places, -1, 0)
    x = x + np.where(np.abs(x) > 30, np.sign(x), 0) * extra[0] / 2  # all that belongs to a goal
    y = y + np.where(np.abs(y) > 33, np.sign(y), 0) * extra[1] / 2  # only the touchlines
    return np.stack([x, y, z], axis=-1)


def outline(extra: np.ndarray) -> list[np.ndarray]:
    """Every marking as a row of points close together, to draw on a picture."""
    lines = [np.linspace(a, b, 80) for a, b in LINES]
    for x, edge in ((0, 0), (41.5, 36), (-41.5, -36)):
        half = np.arccos((abs(x) - abs(edge)) / CIRCLE) if x else np.pi
        angle = np.linspace(-half, half, 80) + (np.pi if x > 0 else 0)
        lines.append(np.c_[x + CIRCLE * np.cos(angle), CIRCLE * np.sin(angle), 0 * angle])
    return [resize(line, extra) for line in lines]
