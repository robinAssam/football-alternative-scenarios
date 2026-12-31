"""Turn a clip's detections into tracks, and score them: python scripts/build_tracks.py

Run scripts/detect_people.py first. Writes the corrected clip to data/tracked and prints
the accuracy before and after the corrections.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from football_no_options.schema import Clip, load_clip, save_clip
from football_no_options.vision.build import build
from football_no_options.vision.camera import Camera
from football_no_options.vision.clean import Corrections, correct, tidy
from football_no_options.vision.detect import frames, model_names
from football_no_options.vision.score import pair_up, score


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", type=Path, default=Path("data/sample"))
    parser.add_argument("--output", type=Path, default=Path("data/tracked"))
    parser.add_argument("--corrections", type=Path, help="default: data/corrections/<match>.yaml")
    parser.add_argument("--botsort", action="store_true", help="compare BoT-SORT instead; saves nothing")
    parser.add_argument("--ids", action="store_true", help="list the automatic ids, to write corrections")
    args = parser.parse_args()

    labels = load_clip(args.clip)
    fps, count, match = labels.info.fps, labels.tracking.frame.nunique(), labels.info.match_id
    detections = pd.read_csv(args.clip / "detections.csv")
    camera, flat = (Camera.load(Path(f"data/camera/{match}{end}.json")) for end in ("", "_flat"))
    tracks = build(detections, camera, frames(args.clip / "video.mp4"), fps, tracker=_botsort(args, fps))
    on_flat = replace(tracks, people=_moved(tracks.people, flat), ball=_moved(tracks.ball, flat))

    if args.ids:
        _list_ids(tidy(on_flat.rows(), fps, count), labels.tracking)
    corrections = (
        Corrections()
        if args.botsort
        else Corrections.load(args.corrections or Path(f"data/corrections/{match}.yaml"))
    )
    columns = {}
    for name, rows, by in (("", tracks.rows(), camera), ("flat ", on_flat.rows(), flat)):
        columns[f"{name}before"] = score(tidy(rows, fps, count), labels.tracking)
        columns[f"{name}after"] = score(tidy(correct(rows, corrections, by), fps, count), labels.tracking)
    print(pd.DataFrame(columns).round(3).to_string())
    if args.botsort:
        return

    names = args.clip / "detections.json"  # older detections have none: one model found everything
    models = json.loads(names.read_text()) if names.exists() else model_names(None)
    info = replace(labels.info, model_versions={**models, "tracker": "ByteTrack"})
    table = tidy(correct(tracks.rows(), corrections, camera), fps, count)
    save_clip(Clip(info, table, labels.events), args.output)
    print(f"saved {args.output}")


def _moved(boxes: pd.DataFrame, camera: Camera) -> pd.DataFrame:
    """The same boxes, placed on the pitch by another camera."""
    x, y = camera.to_pitch(np.c_[(boxes.left + boxes.right) / 2, boxes.get("foot", boxes.bottom)]).T
    return boxes.assign(x=x, y=y)


def _botsort(args, fps: float):
    if not args.botsort:
        return None
    from trackers import BoTSORTTracker

    return BoTSORTTracker(
        frame_rate=fps, track_activation_threshold=0.5, high_conf_det_threshold=0.5, enable_cmc=False
    )


def _list_ids(table: pd.DataFrame, labels: pd.DataFrame) -> None:
    people = table[table.role != "ball"].groupby("track_id")
    summary = people.agg(
        team=("team", "first"), role=("role", "first"), first=("frame", "min"), last=("frame", "max")
    )
    pairs = pair_up(table, labels)
    summary["labels"] = pairs.groupby("ours").label.agg(lambda names: names.value_counts().to_dict())
    print(summary.to_string())


if __name__ == "__main__":
    main()
