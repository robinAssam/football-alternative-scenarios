"""Get any match video ready to be tracked: python scripts/prepare_video.py match.mp4 --output data/clips/mine

Cuts the video into shots, says which ones show the match from above, and saves each of those as
<output>/shot-<number>/video.mp4, with shot.json beside it. Then run scripts/detect_people.py on one.
"""

import argparse
import json
from pathlib import Path

from football_no_options.vision.detect import detector
from football_no_options.vision.shots import (
    FPS,
    LONGEST,
    VideoError,
    cut,
    find_shots,
    judge,
    open_video,
    people_finder,
    small_pictures,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4, help="more is faster but slows the computer")
    parser.add_argument("--longest", type=float, default=LONGEST, help="seconds to keep of each shot")
    args = parser.parse_args()

    try:
        video = open_video(args.video)
        print(f"{video.width} by {video.height}, {video.fps:.0f} pictures a second")
        shots = find_shots(small_pictures(args.video), video.fps)
        shots = judge(video, shots, people_finder(video, detector(args.threads)))
        kept = 0
        for number, shot in enumerate(shots, 1):
            print(
                f"{number:3}  {shot.start / video.fps:6.1f} to {shot.end / video.fps:6.1f} s  {shot.verdict}"
            )
            if not shot.wide:
                continue
            folder, kept = args.output / f"shot-{number}", kept + 1
            count = cut(video, shot, folder / "video.mp4", args.longest)
            details = {
                "fps": FPS,
                "frames": count,
                "width": video.width // 2 * 2,
                "height": video.height // 2 * 2,
                "start_time_s": round(shot.start / video.fps, 2),
                "person": round(shot.person, 1),  # pixels: how high small players are
            }
            (folder / "shot.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
        if not kept:
            raise VideoError(
                "No part of this video shows the match from above, with at least six players in view."
            )
    except VideoError as error:
        parser.exit(1, f"{error}\n")
    print(f"kept {kept} of {len(shots)} shots, in {args.output}")


if __name__ == "__main__":
    main()
