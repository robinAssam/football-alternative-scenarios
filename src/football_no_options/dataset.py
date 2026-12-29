"""Download only the parts of SoccerTrack v2 that a clip needs.

One half is 3.3 GB of video and 2.7 GB of labels. Both files are in time order,
so a clip's share of them (tens of MB) can be fetched on its own.

The dataset is gated: accept its terms on Hugging Face, then run
`hf auth login` once.
"""

import json
import re
import subprocess
from pathlib import Path

REPO = "atomscott/soccertrack-v2"
REVISION = "v1.2"  # the first release in which every annotation lines up with the video
FPS = 25
CREDIT = "SoccerTrack v2 (Scott et al., arXiv:2508.01802), CC BY 4.0"
DEFAULT_DIR = Path("data/raw/soccertrack-v2")

HALF_NAMES = {1: "1st", 2: "2nd"}

# In these videos the first frame is at 1.000 s instead of 0 (dataset notes, v1.2).
VIDEO_STARTS_AT_ONE_SECOND = {
    *[("117092", 2), ("117093", 1), ("118576", 1), ("118576", 2), ("118577", 2), ("118578", 1)],
    *[("128057", 1), ("128057", 2), ("128058", 1), ("128058", 2)],
    *[("132831", 1), ("132831", 2), ("132877", 1), ("132877", 2)],
}

_RECORD_START = re.compile(r"\n        (?=\{)")  # records are indented by 8 spaces
_CHUNK = 250_000  # bytes; several frames' worth of labels


def download(match_id: str, half: int, folder: Path = DEFAULT_DIR) -> dict[str, Path]:
    """Download the small files of a match and return where they are."""
    from huggingface_hub import hf_hub_download

    names = {
        "actions": f"bas/{match_id}/{match_id}_12_class_events.json",
        "events": f"raw/{match_id}/{match_id}_player_nodes.csv",
        "ball": f"ball/{match_id}_{HALF_NAMES[half]}_ball.npz",
    }
    return {
        key: Path(hf_hub_download(REPO, name, repo_type="dataset", revision=REVISION, local_dir=folder))
        for key, name in names.items()
    }


def labels(match_id: str, half: int, first: int, last: int, folder: Path = DEFAULT_DIR) -> list[dict]:
    """Player labels for video frames `first` to `last` (numbered from 1), fetched once."""
    name = f"{match_id}_{HALF_NAMES[half]}"
    cache = Path(folder) / "slices" / f"{name}_{first}_{last}.json"
    if not cache.exists():
        from huggingface_hub import HfFileSystem

        path = f"datasets/{REPO}@{REVISION}/gsr/{match_id}/{name}.json"
        with HfFileSystem().open(path, "rb", block_size=2**20) as file:
            records = read_label_slice(file, file.size, first, last)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(records), encoding="utf-8")
    return json.loads(cache.read_text(encoding="utf-8"))


def video_frame(record: dict) -> int:
    """Video frame of a label: the last six digits of its image id."""
    return int(record["image_id"][-6:])


def read_label_slice(file, size: int, first: int, last: int, chunk: int = _CHUNK) -> list[dict]:
    """Player labels for frames `first` to `last` from an open label file.

    The file lists all images, then all labels in frame order. A binary search
    finds the place where frame `first` begins; reading stops after `last`.
    """
    low, high = 0, size
    while high - low > chunk:
        middle = (low + high) // 2
        file.seek(middle)
        records, _ = _parse(file.read(chunk))
        annotations = _annotations(records)
        # No labels here means we are in the list of images, before the labels,
        # or in the few lines after them, at the very end.
        before = video_frame(annotations[0]) < first if annotations else middle < size - 2 * chunk
        low, high = (middle, high) if before else (low, middle)

    file.seek(low)
    text, found = b"", []
    while True:
        block = file.read(chunk)
        text += block
        records, used = _parse(text)
        text = text[used:]
        for record in _annotations(records):
            if video_frame(record) > last:
                return found
            if record["supercategory"] == "object" and video_frame(record) >= first:
                found.append(record)
        if not block:
            return found


def _annotations(records: list[dict]) -> list[dict]:
    """Player and pitch labels only: the file also lists images and categories."""
    return [r for r in records if "supercategory" in r and "image_id" in r]


def _parse(data: bytes) -> tuple[list[dict], int]:
    """Complete records in a piece of the file, and how many bytes they reach."""
    text = data.decode("ascii", errors="replace")  # one character per byte keeps positions equal
    decoder, records, used = json.JSONDecoder(), [], 0
    for match in _RECORD_START.finditer(text):
        if match.end() < used:
            continue
        try:
            record, used = decoder.raw_decode(text, match.end())
        except ValueError:
            continue  # cut off at the edge of this piece
        records.append(record)
    return records, used


def cut_video(match_id: str, half: int, first: int, last: int, output: Path) -> None:
    """Save video frames `first` to `last` as an MP4, without downloading the half."""
    import imageio_ffmpeg
    from huggingface_hub import get_session, hf_hub_url
    from huggingface_hub.utils import build_hf_headers

    name = f"videos/{match_id}/{match_id}_panorama_{HALF_NAMES[half]}_half.mp4"
    page = hf_hub_url(REPO, name, repo_type="dataset", revision=REVISION)
    # A temporary signed address, so the login token is never passed to ffmpeg.
    reply = get_session().get(page, headers=build_hf_headers(), follow_redirects=False)
    address = reply.headers.get("location", "")
    if not address.startswith("https://"):
        raise RuntimeError(f"No access to {name} (status {reply.status_code}). Run `hf auth login`.")
    offset = 1.0 if (match_id, half) in VIDEO_STARTS_AT_ONE_SECOND else 0.0
    # Aim half a frame early so rounding cannot skip the first frame.
    start = max(0.0, offset + (first - 1.5) / FPS)
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-y", "-ss", f"{start:.3f}", "-i", address]
    command += ["-vf", "setpts=PTS-STARTPTS"]  # the first frame is at exactly 0 s
    command += ["-frames:v", str(last - first + 1), "-an", "-c:v", "libx264", "-crf", "20"]
    command += ["-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]
    output.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr.replace(address, '<video>')[-500:]}")
