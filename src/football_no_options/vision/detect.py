"""Find people and the ball in every frame, with a pretrained RF-DETR.

The model runs through ONNX Runtime on the processor, so no graphics card is
needed. Players far from the camera are only about 25 pixels high in the full
picture, so each frame is cut into overlapping tiles that keep nearly full size.
"""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

MODEL = "onnx-community/rfdetr_medium-ONNX"  # Apache 2.0
MODEL_REVISION = "8553cefdd984bbaeb9d9ca8743d6a6a1c3e29dce"
INPUT = 576  # pixels: the size the model was trained at
CLASSES = {1: "person", 37: "ball"}  # COCO's numbers
COLUMNS = ["frame", "kind", "left", "top", "right", "bottom", "confidence"]

TILE = 640
OVERLAP = 96  # wider than any player, so each is whole in at least one tile
TOP = 125  # one row of tiles from here covers the whole pitch in this camera
LOWEST = 0.1  # the tracker uses weak detections too
SAME = 0.6  # two boxes that overlap this much are one person


def detector(threads: int):
    """A function from an RGB tile to (boxes in pixels, scores per class)."""
    import cv2
    import onnxruntime
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(MODEL, "onnx/model.onnx", revision=MODEL_REVISION, local_dir="data/models/medium")
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    session = onnxruntime.InferenceSession(path, options, providers=["CPUExecutionProvider"])

    def run(tile: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        picture = cv2.resize(tile, (INPUT, INPUT), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
        boxes, logits = session.run(
            ["pred_boxes", "logits"], {"pixel_values": picture.transpose(2, 0, 1)[None]}
        )
        x, y, w, h = (boxes[0] * TILE).T
        return np.c_[x - w / 2, y - h / 2, x + w / 2, y + h / 2], 1 / (1 + np.exp(-logits[0]))

    return run


def tile_starts(width: int) -> list[int]:
    return sorted({min(x, width - TILE) for x in range(0, width - OVERLAP, TILE - OVERLAP)})


def detect_frame(picture: np.ndarray, run) -> list[tuple]:
    """(kind, left, top, right, bottom, confidence) for everything in one RGB frame."""
    width = picture.shape[1]
    found = {kind: [] for kind in CLASSES.values()}
    for start in tile_starts(width):
        boxes, scores = run(picture[TOP : TOP + TILE, start : start + TILE])
        # A box that touches a tile's edge is cut off; the next tile has the whole person.
        cut = ((boxes[:, 0] < 2) & (start > 0)) | ((boxes[:, 2] > TILE - 2) & (start + TILE < width))
        for number, kind in CLASSES.items():
            keep = (scores[:, number] >= LOWEST) & ~cut
            found[kind].append(np.c_[boxes[keep] + [start, TOP, start, TOP], scores[keep, number]])
    return [(kind, *row) for kind, parts in found.items() for row in drop_repeats(np.concatenate(parts))]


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
