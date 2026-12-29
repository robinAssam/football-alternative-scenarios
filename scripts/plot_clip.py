"""Draw a clip on a pitch: python scripts/plot_clip.py [--frame N]"""

import argparse
from pathlib import Path

from football_no_options.plotting import save_animation, save_image
from football_no_options.schema import load_clip


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw a clip on a pitch.")
    parser.add_argument("folder", nargs="?", type=Path, default=Path("data/sample"))
    parser.add_argument("--frame", type=int, help="draw one frame as a PNG instead of a GIF")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    clip = load_clip(args.folder)
    if args.frame is None:
        output = args.output or Path("docs/images/clip.gif")
        output.parent.mkdir(parents=True, exist_ok=True)
        save_animation(clip, output)
    else:
        output = args.output or Path("docs/images") / f"frame_{args.frame}.png"
        output.parent.mkdir(parents=True, exist_ok=True)
        save_image(clip, args.frame, output)
    print(output)


if __name__ == "__main__":
    main()
