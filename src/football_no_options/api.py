"""The API behind the page, and the page itself once it has been built.

    python -m uvicorn football_no_options.api:app

A clip is a folder in the shared format. A `video.mp4` in the same folder is
optional: without it the page plays the 2D pitch alone.
"""

from functools import cache
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .schema import Clip, load_clip

ROOT = Path(__file__).resolve().parents[2]
CLIPS = {"sample": ROOT / "data" / "sample"}
PAGE = ROOT / "web" / "dist"
VIDEO = "video.mp4"


class Pass(BaseModel):
    start_frame: int
    end_frame: int
    team: Literal["Home", "Away"]
    from_id: str
    to_id: str | None  # unknown for a failed pass
    end_x: float
    end_y: float
    completed: bool


class ClipDetails(BaseModel):
    id: str
    fps: float
    frames: int
    pitch_length: float
    pitch_width: float
    credit: str
    has_video: bool
    passes: list[Pass]


class Track(BaseModel):
    """One person or the ball. Lists have one item per frame, null where missing."""

    id: str
    team: Literal["Home", "Away"] | None
    role: Literal["player", "goalkeeper", "referee", "ball"]
    x: list[float | None]
    y: list[float | None]
    source: list[str | None]


def create_app(clips: dict[str, Path], page: Path) -> FastAPI:
    app = FastAPI(title="Football No Options")
    app.add_middleware(GZipMiddleware, minimum_size=1000)

    def folder(clip_id: str) -> Path:
        if clip_id not in clips:
            raise HTTPException(404, f"No clip called {clip_id!r}")
        return clips[clip_id]

    @cache
    def clip(clip_id: str) -> Clip:
        return load_clip(folder(clip_id))

    @app.get("/clips/{clip_id}")
    def details(clip_id: str) -> ClipDetails:
        data = clip(clip_id)
        return ClipDetails(
            id=clip_id,
            fps=data.info.fps,
            frames=frame_count(data),
            pitch_length=data.info.pitch_length,
            pitch_width=data.info.pitch_width,
            credit=data.info.credit,
            has_video=(folder(clip_id) / VIDEO).exists(),
            passes=[Pass(**row | {"to_id": row["to_id"] or None}) for row in data.events.to_dict("records")],
        )

    @app.get("/clips/{clip_id}/tracking")
    def tracking(clip_id: str) -> list[Track]:
        return tracks(clip(clip_id))

    @app.get("/clips/{clip_id}/video")
    def video(clip_id: str) -> FileResponse:
        path = folder(clip_id) / VIDEO
        if not path.exists():
            raise HTTPException(404, "This clip has no video. See README.md for how to cut it.")
        return FileResponse(path, media_type="video/mp4")

    if page.exists():
        app.mount("/", StaticFiles(directory=page, html=True))
    return app


def frame_count(clip: Clip) -> int:
    return int(clip.tracking["frame"].max()) + 1


def tracks(clip: Clip) -> list[Track]:
    """The tracking table as one series per person, which is quick to draw from."""
    frames = range(frame_count(clip))
    result = []
    for track_id, rows in clip.tracking.groupby("track_id"):
        series = rows.set_index("frame")[["x", "y", "source"]].reindex(frames).astype(object)
        series = series.where(series.notna(), None)
        result.append(
            Track(
                id=track_id,
                team=rows["team"].iloc[0] or None,
                role=rows["role"].iloc[0],
                **{name: series[name].tolist() for name in ("x", "y", "source")},
            )
        )
    return result


app = create_app(CLIPS, PAGE)
