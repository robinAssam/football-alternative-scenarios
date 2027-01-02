"""Find the pitch in a shot whose camera turns and zooms: python scripts/find_pitch.py data/raw/mine/shot-3

Run scripts/prepare_video.py first. Writes two files beside the video: pitch.json, with the camera of
every frame, and pitch.jpg, to check it by eye. When it is not sure, run it again with --click and mark
a few points by hand. They are kept in clicks.json.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from football_no_options.vision.find_pitch import MODELS, draw, find_pitch, fit_view, pitch_models
from football_no_options.vision.markings import ON_CROSSBAR, POINTS, outline
from football_no_options.vision.shots import pictures_at
from football_no_options.vision.turning import CLICKED, MIDDLE, VIEW, view_scale

SHOWN = 8  # pictures to check, or to click in
GUIDE = (640, 420)  # pixels: the drawing of the pitch beside the picture
SCALE = 5.6  # pixels per metre in it
GREEN, WHITE, YELLOW = (60, 110, 50), (255, 255, 255), (0, 220, 255)  # blue, green, red: OpenCV's order


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shot", type=Path)
    parser.add_argument("--click", action="store_true", help="mark points by hand first")
    parser.add_argument("--threads", type=int, default=4, help="more is faster but slows the computer")
    args = parser.parse_args()

    video, saved = args.shot / "video.mp4", args.shot / "clicks.json"
    if not video.exists():
        parser.exit(1, f"{video} not found. Run scripts/prepare_video.py first.\n")
    if not (MODELS / "points.onnx").exists():
        parser.exit(1, f"No models in {MODELS}. See docs/methodology/10_moving_camera.md.\n")
    count = json.loads((args.shot / "shot.json").read_text(encoding="utf-8"))["frames"]
    shown = np.linspace(0, count - 1, SHOWN).round().astype(int).tolist()
    clicks = np.array(json.loads(saved.read_text()) if saved.exists() else []).reshape(-1, 4)
    if args.click:
        clicks = Clicks(dict(pictures_at(video, set(shown))), clicks).ask()
        saved.write_text(json.dumps(clicks.tolist()) + "\n", encoding="utf-8")

    camera = find_pitch(video, count, pitch_models(args.threads), clicks)
    print(" " * 40, end="\r")
    ask = f"Run this again with --click, and mark {CLICKED[1]} points in {CLICKED[0]} or more pictures."
    if camera is None:
        parser.exit(1, f"No pitch found. {ask}\n")
    camera.save(args.shot / "pitch.json")
    pictures = [draw(picture, camera, frame) for frame, picture in pictures_at(video, set(shown))]
    sheet = np.vstack([np.hstack(pictures[i : i + 2]) for i in range(0, SHOWN, 2)])
    cv2.imwrite(str(args.shot / "pitch.jpg"), sheet[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
    length, width = camera.pitch
    print(f"pitch {length:.0f} by {width:.0f} m, in {args.shot}. Check the red lines in pitch.jpg.")
    if not camera.sure:
        print(f"Not sure of this one. {ask}")


class Clicks:
    """A window to mark points: click a marking in the picture, then the same one on the drawn pitch."""

    def __init__(self, pictures: dict[int, np.ndarray], clicks: np.ndarray):
        self.pictures, self.frames, self.at = pictures, sorted(pictures), 0
        self.clicks = [tuple(row) for row in clicks.tolist()]
        self.place = None  # clicked in the picture, still without a marking

    def ask(self) -> np.ndarray:
        name = "N: next picture   U: undo   Enter: done"
        cv2.namedWindow(name)
        cv2.setMouseCallback(
            name, lambda event, x, y, *_: event == cv2.EVENT_LBUTTONDOWN and self.click(x, y)
        )
        while (key := cv2.waitKey(30)) not in (13, 27):
            if key == ord("n"):
                self.at, self.place = (self.at + 1) % len(self.frames), None
            elif key == ord("u"):
                self.undo()
            cv2.imshow(name, self.window())
            if cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1:
                break
        cv2.destroyAllWindows()
        return np.array(self.clicks).reshape(-1, 4)

    def click(self, x: int, y: int) -> None:
        if x < VIEW[0]:
            self.place = (x, y)
        elif self.place:
            marking = int(np.linalg.norm(_on_guide(POINTS) - [x - VIEW[0], y], axis=1)[_floor()].argmin())
            frame = self.frames[self.at]
            height, width = self.pictures[frame].shape[:2]
            u, v = (np.array(self.place) - MIDDLE) / view_scale(width, height) + np.array([width, height]) / 2
            self.clicks.append((frame, int(_floor()[marking]), float(u), float(v)))
            self.place = None

    def undo(self) -> None:
        here = [i for i, click in enumerate(self.clicks) if click[0] == self.frames[self.at]]
        if self.place:
            self.place = None
        elif here:
            self.clicks.pop(here[-1])

    def window(self) -> np.ndarray:
        picture = self.pictures[self.frames[self.at]]
        height, width = picture.shape[:2]
        shown = np.zeros((VIEW[1], VIEW[0] + GUIDE[0], 3), np.uint8)
        shown[:, : VIEW[0]] = fit_view(picture)[:, :, ::-1]
        guide = np.full((GUIDE[1], GUIDE[0], 3), GREEN, np.uint8)
        for line in outline(np.zeros(2)):
            cv2.polylines(guide, [_on_guide(line).astype(np.int32)], False, WHITE, 1, cv2.LINE_AA)
        for spot in _on_guide(POINTS[_floor()]).astype(int):
            cv2.circle(guide, tuple(spot.tolist()), 4, WHITE, -1, cv2.LINE_AA)
        marked = [click for click in self.clicks if click[0] == self.frames[self.at]]
        for number, (_, marking, u, v) in enumerate(marked, 1):
            place = (np.array([u, v]) - np.array([width, height]) / 2) * view_scale(width, height) + MIDDLE
            for image, spot in ((shown, place), (guide, _on_guide(POINTS[int(marking)]))):
                spot = spot.astype(int)
                cv2.circle(image, tuple(spot.tolist()), 6, YELLOW, 2, cv2.LINE_AA)
                cv2.putText(
                    image, str(number), tuple((spot + [8, -6]).tolist()), 0, 0.6, YELLOW, 2, cv2.LINE_AA
                )
        if self.place:
            cv2.drawMarker(shown, self.place, YELLOW, cv2.MARKER_CROSS, 20, 2)
        shown[: GUIDE[1], VIEW[0] :] = guide
        now = "now click the same point on the pitch" if self.place else "click a marking in the picture"
        text = f"Picture {self.at + 1} of {len(self.frames)}: {now}"
        cv2.putText(shown, text, (VIEW[0] + 10, GUIDE[1] + 40), 0, 0.6, WHITE, 1, cv2.LINE_AA)
        return shown


def _floor() -> np.ndarray:
    """The markings to choose from: on the drawing, the top of a post is in the same place as its foot."""
    return np.setdiff1d(np.arange(len(POINTS)), ON_CROSSBAR)


def _on_guide(places: np.ndarray) -> np.ndarray:
    return places[..., :2] * [SCALE, -SCALE] + np.array(GUIDE) / 2


if __name__ == "__main__":
    main()
