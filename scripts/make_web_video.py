"""Make the small copy of the sample's video that the page plays: python scripts/make_web_video.py

Needs the full video (scripts/build_clip.py --video). Keeps every frame at its own
time, so the page stays in step with the pitch.
"""

import subprocess
from pathlib import Path

from imageio_ffmpeg import get_ffmpeg_exe

SAMPLE = Path("data/sample")
WIDTH = 2048  # half of the full video


def main() -> None:
    video = SAMPLE / "web.mp4"
    options = f"-vf scale={WIDTH}:-2 -c:v libx264 -preset slow -crf 28 -g 50 -pix_fmt yuv420p -an"
    command = [
        get_ffmpeg_exe(),
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(SAMPLE / "video.mp4"),
        *options.split(),
    ]
    # The index goes first, so the video can start before it has all arrived.
    subprocess.run([*command, "-map_metadata", "-1", "-movflags", "+faststart", str(video)], check=True)
    print(f"{video}: {video.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
