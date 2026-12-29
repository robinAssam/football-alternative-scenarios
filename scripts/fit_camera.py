"""Fit the camera of a match to its marked pitch points: python scripts/fit_camera.py"""

import argparse
from pathlib import Path

import numpy as np

from football_no_options.dataset import DEFAULT_DIR, REPO, REVISION
from football_no_options.vision.camera import fit, held_out_errors, read_marked_points


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match", default="117093")
    match = parser.parse_args().match

    name = f"raw/{match}/{match}_keypoints.json"
    path = DEFAULT_DIR / name
    if not path.exists():
        from huggingface_hub import hf_hub_download

        hf_hub_download(REPO, name, repo_type="dataset", revision=REVISION, local_dir=DEFAULT_DIR)
    pixels, metres = read_marked_points(path)
    # The second is only for scoring: the dataset's labels fit a flat pitch better.
    for name, domed in ((match, True), (f"{match}_flat", False)):
        middle, most, worst = np.quantile(held_out_errors(pixels, metres, domed=domed), [0.5, 0.9, 1])
        output = Path("data/camera") / f"{name}.json"
        fit(pixels, metres, domed=domed).save(output)
        print(
            f"{output}: {len(pixels)} points, error where not used for fitting: "
            f"median {middle:.2f} m, 90% {most:.2f} m, worst {worst:.2f} m"
        )


if __name__ == "__main__":
    main()
