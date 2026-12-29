"""Find people and the ball in the sample's video: python scripts/detect_people.py

Takes about 45 minutes without a graphics card. It saves as it goes: stop it with
Ctrl+C and run it again to continue. Writes data/sample/detections.csv.
"""

import argparse
import time
from pathlib import Path

import pandas as pd

from football_no_options.vision.detect import COLUMNS, as_table, detect_frame, detector, frames

SAVE_EVERY = 25


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", type=Path, default=Path("data/sample"))
    parser.add_argument("--threads", type=int, default=4, help="more is faster but slows the computer")
    args = parser.parse_args()

    output, unfinished = args.clip / "detections.csv", args.clip / "detections.part.csv"
    done = -1
    if unfinished.exists():
        done = int(pd.read_csv(unfinished).frame.max())
        print(f"continuing after frame {done}")
    else:
        pd.DataFrame(columns=COLUMNS).to_csv(unfinished, index=False)

    run, rows, start = detector(args.threads), [], time.time()

    def save() -> None:
        as_table(rows).to_csv(unfinished, mode="a", header=False, index=False, lineterminator="\n")
        rows.clear()

    for number, picture in frames(args.clip / "video.mp4"):
        if number <= done:
            continue
        rows += [(number, *found) for found in detect_frame(picture, run)]
        if (number + 1) % SAVE_EVERY == 0:
            save()
            print(f"frame {number}, {(time.time() - start) / (number - done):.1f} s each", flush=True)
    save()
    unfinished.replace(output)
    print(output)


if __name__ == "__main__":
    main()
