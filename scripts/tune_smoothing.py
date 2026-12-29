"""How to get speeds from positions rounded to a grid: python scripts/tune_smoothing.py

SoccerTrack's positions are rounded to about 1.05 x 0.68 m. Here Metrica Game 1's
finer positions are rounded in the same way, smoothed with different windows, and
compared with the speeds from the originals. The best window and its errors are the
constants in `what_if.py`.
"""

import numpy as np

from football_no_options.metrica import load
from football_no_options.what_if import smooth

GRID = {"x": 1.05, "y": 0.68}


def main() -> None:
    _, table = load(1)
    first_half = table[table.Period == 1]
    names = [c[:-3] for c in table if c.endswith("_vx") and first_half[c].notna().all()]
    print("window   velocity error   position error   (standard deviation per axis; m/s and m)")
    for window in (7, 15, 25, 31, 37, 43, 51, 63):
        speed_errors, position_errors = [], []
        for axis, step in GRID.items():
            truth = first_half[[f"{n}_{axis}" for n in names]].to_numpy()
            speed = first_half[[f"{n}_v{axis}" for n in names]].to_numpy()
            position, velocity = smooth(np.round(truth / step) * step, 25, window)
            speed_errors.append(velocity - speed)
            position_errors.append(position - truth)
        print(f"{window:6d}   {np.std(speed_errors):14.2f}   {np.std(position_errors):14.2f}")


if __name__ == "__main__":
    main()
