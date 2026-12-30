"""How far off are our tracked positions and speeds? python scripts/measure_tracking_error.py

Compares our tracking with the dataset's labels, both smoothed as the what-if does it.
The labels have errors too, so this is the disagreement between the two and not our error
alone. `what_if.py` uses the speed and the part of the position that varies. The steady part
is mostly a shift that players near each other share, so it hardly changes a pass.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import football_no_options.what_if as what_if
from football_no_options.schema import load_clip


def smoothed(clip, window: int) -> pd.DataFrame:
    what_if.WINDOW = window
    return what_if.wide_table(clip)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ours", type=Path, default=Path("data/tracked"))
    parser.add_argument("--labels", type=Path, default=Path("data/sample"))
    args = parser.parse_args()
    ours, labels = load_clip(args.ours), load_clip(args.labels)
    truth = smoothed(labels, what_if.WINDOW)
    names = [c[:-2] for c in truth if c.endswith("_x") and c != "ball_x"]
    print("window   speed (m/s)   position (m)   of which steady   varying     (typical error per axis)")
    for window in (15, 25, 37, 51, 63):
        table = smoothed(ours, window)
        speed, position, steady = [], [], []
        for name in names:
            for axis in ("x", "y"):
                speed.append(table[f"{name}_v{axis}"] - truth[f"{name}_v{axis}"])
                away = table[f"{name}_{axis}"] - truth[f"{name}_{axis}"]
                position.append(away)
                steady.append(away * 0 + away.mean())
        speed, position, steady = (
            np.sqrt(np.nanmean(np.square(pd.concat(p)))) for p in (speed, position, steady)
        )
        varying = np.sqrt(position**2 - steady**2)
        print(f"{window:6d}   {speed:11.2f}   {position:12.2f}   {steady:15.2f}   {varying:7.2f}")


if __name__ == "__main__":
    main()
