"""List good clips in a half: python scripts/find_clips.py

A good clip is open play (no throw-in, free kick, goal or ball out), has
several passes, and at least one moment where a team-mate further forward was
open but not chosen. Those moments are what the what-if is for.

"Open" is a rough rule for choosing a clip, not the pass model.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from football_no_options.dataset import FPS, download, labels
from football_no_options.truth import build_clip, load_actions, load_passes

STOPPAGES = ["OUT", "THROW IN", "FREE KICK", "GOAL"]
MARGIN = FPS  # keep stoppages at least this many frames away


def windows(passes: pd.DataFrame, actions: pd.DataFrame, length: int, count: int) -> list[tuple[int, int]]:
    """The non-overlapping windows with the most passes and no stoppage."""
    stops = actions.loc[actions["label"].isin(STOPPAGES), "frame"].to_numpy()
    found = []
    for first in range(1, int(actions["frame"].max()) - length, FPS):
        last = first + length - 1
        if ((stops >= first - MARGIN) & (stops <= last + MARGIN)).any():
            continue
        inside = (passes["start"] >= first + 2 * FPS) & (passes["end"] <= last - FPS)
        found.append((int(inside.sum()), first, last))
    chosen = []
    for _, first, last in sorted(found, key=lambda w: (-w[0], w[1])):
        if all(last < a or first > b for a, b in chosen):
            chosen.append((first, last))
    return chosen[:count]


def open_options(clip, event) -> list[str]:
    """Team-mates who were open and at least 5 m further forward than the real target."""
    now = clip.tracking[(clip.tracking["frame"] == event.start_frame) & (clip.tracking["team"] != "")]
    direction = 1 if event.team == "Home" else -1
    passer = now.loc[now["track_id"] == event.from_id, ["x", "y"]].to_numpy()[0]
    opponents = now.loc[now["team"] != event.team, ["x", "y"]].to_numpy()
    offside_line = max(np.sort(opponents[:, 0] * direction)[-2], passer[0] * direction, 0)
    options = []
    for mate in now[now["team"] == event.team].itertuples():
        spot = np.array([mate.x, mate.y])
        distance = np.linalg.norm(spot - passer)
        if mate.track_id in (event.from_id, event.to_id) or mate.role == "goalkeeper":
            continue
        if (mate.x - event.end_x) * direction < 5 or not 8 <= distance <= 40:
            continue
        if mate.x * direction > offside_line:
            continue
        along = np.clip((opponents - passer) @ (spot - passer) / distance**2, 0, 1)
        lane = np.linalg.norm(opponents - (passer + along[:, None] * (spot - passer)), axis=1)
        if np.linalg.norm(opponents - spot, axis=1).min() >= 4 and lane.min() >= 2:
            options.append(mate.track_id)
    return options


def main() -> None:
    parser = argparse.ArgumentParser(description="List good clips in a half.")
    parser.add_argument("--match", default="117093")
    parser.add_argument("--half", type=int, default=1, choices=[1, 2])
    parser.add_argument("--seconds", type=int, default=25)
    parser.add_argument("--count", type=int, default=8, help="how many clips to look at closely")
    args = parser.parse_args()

    files = download(args.match, args.half)
    passes = load_passes(files["events"], files["actions"], args.half)
    actions = load_actions(files["actions"], args.half)
    chosen = windows(passes, actions, args.seconds * FPS, args.count)
    with ThreadPoolExecutor(4) as pool:
        fetched = list(pool.map(lambda w: labels(args.match, args.half, *w), chosen))
    for (first, last), records in zip(chosen, fetched, strict=True):
        clip = build_clip(records, files["ball"], passes, args.match, args.half, first, last)
        people = clip.tracking[clip.tracking["team"] != ""].groupby("frame").size()
        minute, second = divmod((first - 1) // FPS, 60)
        print(
            f"\nframes {first}-{last} ({minute}:{second:02d}): {len(clip.events)} passes, "
            f"{(~clip.events['completed']).sum()} failed, {people.min()}-{people.max()} players"
        )
        for event in clip.events.itertuples():
            options = open_options(clip, event)
            if options:
                target = event.to_id or "nobody"
                print(f"  {event.start_frame / FPS:5.1f}s {event.from_id} to {target}; open: {options}")


if __name__ == "__main__":
    main()
