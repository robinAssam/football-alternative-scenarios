"""Build a clip from the dataset's labels: python scripts/build_clip.py

Writes clip.json, tracking.csv and events.csv. With --video it also cuts the
matching piece of video to data/clips/, which is not committed.
"""

import argparse
from pathlib import Path

from football_no_options.dataset import cut_video, download, labels
from football_no_options.schema import save_clip
from football_no_options.truth import build_clip, load_passes


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a clip from the dataset's labels.")
    parser.add_argument("--match", default="117093")
    parser.add_argument("--half", type=int, default=1, choices=[1, 2])
    parser.add_argument("--first", type=int, default=23976, help="first video frame, counting from 1")
    parser.add_argument("--last", type=int, default=24600, help="last video frame")
    parser.add_argument("--output", type=Path, default=Path("data/sample"))
    parser.add_argument("--video", action="store_true", help="also cut the video")
    args = parser.parse_args()

    files = download(args.match, args.half)
    passes = load_passes(files["events"], files["actions"], args.half)
    records = labels(args.match, args.half, args.first, args.last)
    clip = build_clip(records, files["ball"], passes, args.match, args.half, args.first, args.last)
    save_clip(clip, args.output)
    print(f"{args.output}: {len(clip.tracking)} positions, {len(clip.events)} passes")

    if args.video:
        video = Path("data/clips") / f"{args.match}_{args.half}_{args.first}_{args.last}.mp4"
        cut_video(args.match, args.half, args.first, args.last, video)
        print(f"{video}: {video.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
