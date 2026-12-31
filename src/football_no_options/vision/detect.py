"""Find people and the ball in every frame, with a pretrained RF-DETR.

The model runs through ONNX Runtime on the processor, so no graphics card is
needed. Players far from the camera are only about 25 pixels high in the full
picture, so each frame is cut into overlapping tiles that keep nearly full size.

A second RF-DETR, trained further on football pictures, finds only the ball. Without
its file the pretrained model finds the ball too, with many more mistakes.
"""

import hashlib
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

MODEL = "onnx-community/rfdetr_medium-ONNX"  # Apache 2.0
MODEL_REVISION = "8553cefdd984bbaeb9d9ca8743d6a6a1c3e29dce"
INPUT = 576  # pixels: the size the model was trained at
BALL_MODEL = Path("data/models/ball/ball.onnx")
BALL_INPUT = 640
BALL_SURE = 0.5  # weaker finds are mostly shoes
MEAN = np.array([0.485, 0.456, 0.406], np.float32)  # the colours the ball model was trained with
SPREAD = np.array([0.229, 0.224, 0.225], np.float32)
CLASSES = {1: "person", 37: "ball"}  # COCO's numbers
COLUMNS = ["frame", "kind", "left", "top", "right", "bottom", "confidence"]

TILE = 640
OVERLAP = 96  # wider than any player, so each is whole in at least one tile
TOP = 125  # one row of tiles from here covers the whole pitch in this camera
LOWEST = 0.1  # the tracker uses weak detections too
SAME = 0.6  # two boxes that overlap this much are one person
SAME_BALL = 0.3


def detector(threads: int):
    """A function from an RGB tile to (boxes in pixels, scores per class)."""
    import cv2
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(MODEL, "onnx/model.onnx", revision=MODEL_REVISION, local_dir="data/models/medium")
    session = _session(path, threads)

    def run(tile: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        picture = cv2.resize(tile, (INPUT, INPUT), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
        boxes, logits = session.run(
            ["pred_boxes", "logits"], {"pixel_values": picture.transpose(2, 0, 1)[None]}
        )
        return _corners(boxes[0]), _chance(logits[0])

    return run


def ball_detector(threads: int, path: Path = BALL_MODEL):
    """A function from an RGB tile to (boxes in pixels, score per box), for the ball only."""
    import cv2

    session = _session(path, threads)
    name = session.get_inputs()[0].name

    def run(tile: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        picture = cv2.resize(tile, (BALL_INPUT, BALL_INPUT), interpolation=cv2.INTER_LINEAR)
        picture = (picture.astype(np.float32) / 255 - MEAN) / SPREAD
        boxes, logits = session.run(["dets", "labels"], {name: picture.transpose(2, 0, 1)[None]})
        return _corners(boxes[0]), _chance(logits[0][:, 0])

    return run


def model_names(ball: Path | None) -> dict[str, str]:
    """Which models found what, to keep with the clip. `ball` is the ball model's file, if used."""
    names = {"detector": f"{MODEL}@{MODEL_REVISION[:7]}"}
    if ball:
        names["ball_detector"] = f"{ball.name}@{hashlib.sha256(ball.read_bytes()).hexdigest()[:7]}"
    return names


def _session(path: Path | str, threads: int):
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    return onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def _corners(boxes: np.ndarray) -> np.ndarray:
    """Pixels in the tile, from a centre and a size between 0 and 1."""
    x, y, w, h = (boxes * TILE).T
    return np.c_[x - w / 2, y - h / 2, x + w / 2, y + h / 2]


def _chance(logits: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-logits))


def tile_starts(width: int) -> list[int]:
    return sorted({min(x, width - TILE) for x in range(0, width - OVERLAP, TILE - OVERLAP)})


def detect_frame(picture: np.ndarray, run, run_ball=None) -> list[tuple]:
    """(kind, left, top, right, bottom, confidence) for everything in one RGB frame.

    With `run_ball` the ball comes from that model alone.
    """
    width = picture.shape[1]
    found = {kind: [] for kind in CLASSES.values()}
    for start in tile_starts(width):
        tile, corner = picture[TOP : TOP + TILE, start : start + TILE], [start, TOP, start, TOP]
        boxes, scores = run(tile)
        # A box that touches a tile's edge is cut off; the next tile has the whole person.
        cut = ((boxes[:, 0] < 2) & (start > 0)) | ((boxes[:, 2] > TILE - 2) & (start + TILE < width))
        for number, kind in CLASSES.items():
            if kind == "ball" and run_ball:
                continue
            keep = (scores[:, number] >= LOWEST) & ~cut
            found[kind].append(np.c_[boxes[keep] + corner, scores[keep, number]])
        if run_ball:
            boxes, scores = run_ball(tile)
            keep = scores >= BALL_SURE
            found["ball"].append(np.c_[boxes[keep] + corner, scores[keep]])
    same = {"person": SAME, "ball": SAME_BALL if run_ball else SAME}
    return [
        (kind, *row)
        for kind, parts in found.items()
        for row in drop_repeats(np.concatenate(parts), same[kind])
    ]


def drop_repeats(boxes: np.ndarray, same: float = SAME) -> np.ndarray:
    """Keep the most confident of boxes that overlap by more than `same` (intersection over union)."""
    boxes = boxes[np.argsort(-boxes[:, 4])]
    kept = []
    for box in boxes:
        if all(overlap(box, other) <= same for other in kept):
            kept.append(box)
    return np.array(kept).reshape(-1, 5)


def overlap(a, b) -> float:
    across = min(a[2], b[2]) - max(a[0], b[0])
    down = min(a[3], b[3]) - max(a[1], b[1])
    if across <= 0 or down <= 0:
        return 0.0
    shared = across * down
    return shared / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared)


def frames(video: Path) -> Iterator[tuple[int, np.ndarray]]:
    """Every frame of a video, in RGB."""
    import cv2

    if not Path(video).exists():
        raise FileNotFoundError(f"{video} not found. See README.md for how to cut it.")
    reader = cv2.VideoCapture(str(video))
    try:
        number = 0
        while True:
            ok, picture = reader.read()
            if not ok:
                return
            yield number, cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)
            number += 1
    finally:
        reader.release()


def as_table(rows: list[tuple]) -> pd.DataFrame:
    table = pd.DataFrame(rows, columns=COLUMNS)
    pixels = ["left", "top", "right", "bottom"]
    # astype: with no rows the columns are not numbers yet, and cannot be rounded
    return table.assign(
        **table[pixels].astype(float).round(1), confidence=table.confidence.astype(float).round(3)
    )
