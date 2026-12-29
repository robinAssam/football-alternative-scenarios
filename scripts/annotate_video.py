"""Draw our tracking on the video, above the pitch: python scripts/annotate_video.py

Writes data/tracked/annotated.mp4, and with --preview a picture of one moment.
"""

import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from football_no_options.schema import BALL_ID, load_clip
from football_no_options.vision.camera import Camera
from football_no_options.vision.detect import frames

WIDTH, STRIP, BELOW = 1920, (100, 690), 660  # pixels: picture width, rows of the panorama to show, lower half
CLOSE = (460, 330)  # pixels of the panorama shown larger, around the ball
COLOURS = {"Home": (31, 95, 191), "Away": (217, 84, 30), "": (90, 90, 90), "ball": (255, 212, 0)}
GRASS, LINES = (244, 247, 242), (138, 151, 138)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", type=Path, default=Path("data/tracked"))
    parser.add_argument("--video", type=Path, default=Path("data/sample/video.mp4"))
    parser.add_argument("--preview", type=int, metavar="FRAME", help="only draw this frame")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    clip = load_clip(args.clip)
    camera = Camera.load(Path(f"data/camera/{clip.info.match_id}.json"))
    boxes = pd.read_csv(args.video.parent / "detections.csv")
    boxes = boxes[(boxes.kind == "person") & (boxes.confidence > 0.3)]
    boxes["x"], boxes["y"] = camera.to_pitch(np.c_[(boxes.left + boxes.right) / 2, boxes.bottom]).T
    boxes, rows = dict(list(boxes.groupby("frame"))), dict(list(clip.tracking.groupby("frame")))
    ball_at = _ball_in_picture(clip.tracking, camera)

    if args.preview is not None:
        picture = next(p for n, p in frames(args.video) if n == args.preview)
        drawn = draw(picture, rows[args.preview], boxes.get(args.preview), ball_at[args.preview], clip.info)
        output = args.output or Path("docs/images/tracking.jpg")
        cv2.imwrite(str(output), drawn[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(output)
        return

    import imageio_ffmpeg

    output = args.output or args.clip / "annotated.mp4"
    height = STRIP[1] * WIDTH // 4096 - STRIP[0] * WIDTH // 4096 + BELOW
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24"]
    command += ["-s", f"{WIDTH}x{height // 2 * 2}", "-r", str(clip.info.fps), "-i", "-", "-c:v", "libx264"]
    command += ["-preset", "veryfast", "-threads", "4", "-crf", "23", "-pix_fmt", "yuv420p", str(output)]
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
    for number, picture in frames(args.video):
        drawn = draw(picture, rows[number], boxes.get(number), ball_at[number], clip.info)
        encoder.stdin.write(np.ascontiguousarray(drawn[: height // 2 * 2]).tobytes())
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError("ffmpeg failed")
    print(output)


def draw(picture, rows, boxes, ball, info) -> np.ndarray:
    picture = picture.copy()
    people = rows[rows.track_id != BALL_ID]
    if boxes is not None:
        for person in people.itertuples():
            away = np.hypot(boxes.x - person.x, boxes.y - person.y)
            if away.min() < 1.5:
                _box(picture, boxes.loc[away.idxmin()], person)
    if (rows.track_id == BALL_ID).any():
        cv2.circle(picture, ball, 9, COLOURS["ball"], 2, cv2.LINE_AA)

    scale = WIDTH / picture.shape[1]
    strip = picture[STRIP[0] : STRIP[1]]
    strip = cv2.resize(
        strip, (WIDTH, int(STRIP[1] * scale) - int(STRIP[0] * scale)), interpolation=cv2.INTER_AREA
    )
    x0 = int(np.clip(ball[0] - CLOSE[0] / 2, 0, picture.shape[1] - CLOSE[0]))
    y0 = int(np.clip(ball[1] - CLOSE[1] / 2, 0, picture.shape[0] - CLOSE[1]))
    close = picture[y0 : y0 + CLOSE[1], x0 : x0 + CLOSE[0]]
    close = cv2.resize(close, (CLOSE[0] * BELOW // CLOSE[1], BELOW), interpolation=cv2.INTER_CUBIC)
    pitch = _pitch(WIDTH - close.shape[1], rows, info)
    return np.vstack([strip, np.hstack([close, pitch])])


def _box(picture, box, person) -> None:
    colour = COLOURS[person.team]
    left, top, right, bottom = (int(round(v)) for v in (box.left, box.top, box.right, box.bottom))
    cv2.rectangle(picture, (left, top), (right, bottom), colour, 2)
    size = cv2.getTextSize(person.track_id, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
    cv2.rectangle(picture, (left - 1, top - size[1] - 7), (left + size[0] + 4, top), colour, -1)
    cv2.putText(picture, person.track_id, (left + 2, top - 4), 0, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def _pitch(width: int, rows, info) -> np.ndarray:
    image = np.full((BELOW, width, 3), GRASS, np.uint8)
    scale = min((width - 40) / info.pitch_length, (BELOW - 40) / info.pitch_width)

    def at(x, y):
        return int(width / 2 + x * scale), int(BELOW / 2 - y * scale)

    half, across = info.pitch_length / 2, info.pitch_width / 2
    cv2.rectangle(image, at(-half, across), at(half, -across), LINES, 2)
    cv2.line(image, at(0, across), at(0, -across), LINES, 2)
    cv2.circle(image, at(0, 0), int(9.15 * scale), LINES, 2, cv2.LINE_AA)
    for side in (-1, 1):
        for depth, reach in ((16.5, 20.16), (5.5, 9.16)):
            cv2.rectangle(image, at(side * half, reach), at(side * (half - depth), -reach), LINES, 2)
    for person in rows[rows.track_id != BALL_ID].itertuples():
        colour, spot = np.array(COLOURS[person.team]), at(person.x, person.y)
        if person.source == "interpolated":
            colour = (colour + 255) // 2  # faded, as on the page
        cv2.circle(image, spot, 14, colour.tolist(), -1, cv2.LINE_AA)
        text = person.track_id[1:]
        size = cv2.getTextSize(text, 0, 0.45, 1)[0]
        cv2.putText(
            image, text, (spot[0] - size[0] // 2, spot[1] + 5), 0, 0.45, (255, 255, 255), 1, cv2.LINE_AA
        )
    for ball in rows[rows.track_id == BALL_ID].itertuples():
        cv2.circle(image, at(ball.x, ball.y), 7, COLOURS["ball"], -1, cv2.LINE_AA)
        cv2.circle(image, at(ball.x, ball.y), 7, (0, 0, 0), 1, cv2.LINE_AA)
    return image


def _ball_in_picture(tracking: pd.DataFrame, camera: Camera) -> dict[int, tuple[int, int]]:
    """Where the ball is in the panorama, found by looking up its metres on a grid of pixels."""
    v, u = np.mgrid[100:800:4, 0:4096:4]
    grid = np.c_[u.ravel(), v.ravel()]
    metres = camera.to_pitch(grid)
    keep = np.abs(metres).max(axis=1) < 60
    grid, metres = grid[keep], metres[keep]
    ball = tracking[tracking.track_id == BALL_ID].set_index("frame")[["x", "y"]]
    ball = ball.reindex(range(tracking.frame.max() + 1)).interpolate(limit_direction="both")
    return {
        frame: tuple(int(v) for v in grid[np.hypot(*(metres - [x, y]).T).argmin()])
        for frame, x, y in ball.itertuples()
    }


if __name__ == "__main__":
    main()
