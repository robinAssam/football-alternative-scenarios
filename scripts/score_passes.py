"""Score every clip's real passes, and the suggested ones, once: python scripts/score_passes.py

They never change, so the page reads them from `passes.json` next to the clip instead of
making a small server work them out again. Run this after changing a clip or the model;
the tests fail if it was forgotten.
"""

import sys
from concurrent.futures import ProcessPoolExecutor

from football_no_options.api import CLIPS, save_scores


def main() -> None:
    names = sys.argv[1:] or list(CLIPS)
    with ProcessPoolExecutor(3) as pool:
        for name, count in zip(names, pool.map(_save, names), strict=True):
            print(f"{name}: {count} passes")


def _save(name: str) -> int:
    return save_scores(CLIPS[name].folder)


if __name__ == "__main__":
    main()
