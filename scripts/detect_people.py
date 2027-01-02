"""Find people and the ball in the sample's video: python scripts/detect_people.py

Takes about 45 minutes without a graphics card, and about twice that with the ball model
in data/models/ball. It saves as it goes: stop it with
Ctrl+C and run it again to continue. Writes data/sample/detections.csv, and the models' names in
detections.json.
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from football_no_options.vision.detect import (
    BALL_MODEL,
    COLUMNS,
    SEEN,
    as_table,
    ball_detector,
    detect_frame,
    detector,
    frames,
    model_names,
    rows_for,
)

SAVE_EVERY = 25


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", type=Path, default=Path("data/sample"))
    parser.add_argument("--threads", type=int, default=4, help="more is faster but slows the computer")
    parser.add_argument("--ball", type=Path, default=BALL_MODEL, help="the ball model's .onnx file")
    parser.add_argument(
        "--person", type=float, help="height of small players, in pixels; default: from shot.json"
    )
    args = parser.parse_args()

    ball = args.ball if args.ball.exists() else None
    if ball is None and args.ball != BALL_MODEL:
        parser.error(f"{args.ball} not found")
    if ball is None:
        print(f"{BALL_MODEL} not found: the pretrained model finds the ball too, less well")
    models = model_names(ball)

    output, unfinished = args.clip / "detections.csv", args.clip / "detections.part.csv"
    names, done = args.clip / "detections.json", -1
    if unfinished.exists():
        if names.exists() and json.loads(names.read_text()) != models:
            parser.error(f"{unfinished} was made with other models: delete it to start again")
        done = int(pd.read_csv(unfinished).frame.max())
        print(f"continuing after frame {done}")
    else:
        pd.DataFrame(columns=COLUMNS).to_csv(unfinished, index=False)
        names.write_text(json.dumps(models, indent=2) + "\n")

    run, run_ball = detector(args.threads), ball_detector(args.threads, ball) if ball else None
    rows, start = [], time.time()

    def save() -> None:
        as_table(rows).to_csv(unfinished, mode="a", header=False, index=False, lineterminator="\n")
        rows.clear()

    shot, tiles = args.clip / "shot.json", None
    person = args.person or (json.loads(shot.read_text())["person"] if shot.exists() else SEEN)
    for number, picture in frames(args.clip / "video.mp4"):
        if number <= done:
            continue
        tiles = tiles or rows_for(picture.shape[1], picture.shape[0], person)
        rows += [(number, *found) for found in detect_frame(picture, run, run_ball, tiles)]
        if (number + 1) % SAVE_EVERY == 0:
            save()
            print(f"frame {number}, {(time.time() - start) / (number - done):.1f} s each", flush=True)
    save()
    unfinished.replace(output)
    print(output)


if __name__ == "__main__":
    main()
