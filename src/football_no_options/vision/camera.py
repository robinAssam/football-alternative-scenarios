"""Where on the pitch is a pixel?

The panorama is stitched from several cameras and behaves like a picture on the
inside of a cylinder: across the picture is an angle, up and down is a slope.
Each pixel is therefore a ray from the camera, and a player's feet are where
that ray meets the ground.

The ground is not flat: pitches are built slightly higher in the middle so that rain
runs off. From a low camera, 30 cm of height moves a far point by over a metre, so
the fit includes the height of the dome.
"""

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

# Camera axes (right, down, forward) in pitch axes (+x along, +y away, +z up).
_LOOKING_ACROSS = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=float)
START = [1500, 2050, 500, 0, 0, -0.3, 0, 0, 0, -50, 10, 0]
SCALE = [100, 100, 100, 0.05, 0.05, 0.1, 0.1, 0.1, 3, 3, 3, 0.1]
HALF_LENGTH, HALF_WIDTH = 52.5, 34.0


@dataclass(frozen=True)
class Camera:
    focal: float  # pixels per radian
    centre_u: float
    centre_v: float
    stretch: float  # corrections to the height of the picture: overall,
    stretch_edges: float  # and growing towards its left and right edges
    turn_x: float  # rotation vector
    turn_y: float
    turn_z: float
    x: float  # position in metres
    y: float
    z: float  # above the touchlines
    dome: float = 0.0  # height of the pitch's middle above its edges, in metres

    def to_pitch(self, pixels) -> np.ndarray:
        """Metres on the ground for (n, 2) pixels. Not a number at or above the horizon."""
        pixels = np.asarray(pixels, dtype=float).reshape(-1, 2)
        rays = self._rays(pixels)
        down = np.where(rays[:, 2] < -1e-4, rays[:, 2], np.nan)
        ground = np.zeros(len(pixels))
        for _ in range(12):  # where the ray lands depends on the height there: settles quickly
            spots = np.array([self.x, self.y]) + rays[:, :2] * ((ground - self.z) / down)[:, None]
            ground = self._height(spots)
        return spots

    def _height(self, spots: np.ndarray) -> np.ndarray:
        x, y = spots[:, 0] / HALF_LENGTH, spots[:, 1] / HALF_WIDTH
        return self.dome * np.clip(1 - x**2, 0, 1) * np.clip(1 - y**2, 0, 1)

    def _rays(self, pixels: np.ndarray) -> np.ndarray:
        angle = (pixels[:, 0] - self.centre_u) / self.focal
        slope = (pixels[:, 1] - self.centre_v) / self.focal
        slope = slope * (1 + self.stretch + self.stretch_edges * angle**2)
        rays = np.c_[np.sin(angle), slope, np.cos(angle)]
        turn = Rotation.from_rotvec([self.turn_x, self.turn_y, self.turn_z]).as_matrix()
        return rays @ _LOOKING_ACROSS.T @ turn.T

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8", newline="\n")

    @classmethod
    def load(cls, path: Path) -> "Camera":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def fit(pixels: np.ndarray, metres: np.ndarray, start: Camera | None = None, domed: bool = True) -> Camera:
    """The camera that best explains marked points on the pitch. `domed=False` assumes flat ground."""
    count = len(START) if domed else len(START) - 1  # the dome is the last number

    def misses(numbers):
        # A trial camera may put a point above the horizon; count that as a large miss.
        return np.nan_to_num(Camera(*numbers).to_pitch(pixels) - metres, nan=500.0).ravel()

    first = [getattr(start, f.name) for f in fields(Camera)] if start else START
    first = first[:count]
    # soft_l1: one badly marked point must not bend the whole fit.
    result = least_squares(misses, first, x_scale=SCALE[:count], loss="soft_l1", f_scale=0.3, max_nfev=500)
    return Camera(*(float(n) for n in result.x))


def held_out_errors(
    pixels: np.ndarray, metres: np.ndarray, folds: int = 13, domed: bool = True
) -> np.ndarray:
    """Error in metres at each point, from a camera fitted without that point's group."""
    start, fold = fit(pixels, metres, domed=domed), np.arange(len(pixels)) % folds
    errors = np.empty(len(pixels))
    for k in range(folds):
        out = fold == k
        camera = fit(pixels[~out], metres[~out], start, domed)
        errors[out] = np.linalg.norm(camera.to_pitch(pixels[out]) - metres[out], axis=1)
    return errors


def read_marked_points(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """SoccerTrack's hand-marked points: pixels, and metres in our coordinates.

    The file counts metres from the far left corner, with y towards the camera.
    """
    points = json.loads(Path(path).read_text(encoding="utf-8"))
    corner = np.array([[float(n) for n in key.strip("()").split(",")] for key in points])
    return np.array(list(points.values()), dtype=float), np.c_[corner[:, 0] - 52.5, 34 - corner[:, 1]]
