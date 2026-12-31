"""The API behind the page, and the page itself once it has been built.

    python -m uvicorn football_no_options.api:app

A clip is a folder in the shared format. Its video is optional: without it the
page plays the 2D pitch alone.
"""

from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from .schema import Clip, load_clip
from .what_if import WhatIf, WhatIfError

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
PAGE = ROOT / "web" / "dist"
VIDEO = "web.mp4"  # the small copy: scripts/make_web_video.py
SCORES = "passes.json"  # the real passes, scored in advance: scripts/score_passes.py


@dataclass(frozen=True)
class Source:
    """Where a clip's files are."""

    folder: Path
    video: Path


# Every clip twice: with our own tracking, and with the dataset's labels to compare.
CLIPS = {
    "sample": Source(DATA / "tracked", DATA / "sample" / VIDEO),
    "sample-labels": Source(DATA / "sample", DATA / "sample" / VIDEO),
}
for _match in ("128057", "132877"):
    _folder = DATA / "clips" / _match
    CLIPS[_match] = Source(_folder / "tracked", _folder / VIDEO)
    CLIPS[f"{_match}-labels"] = Source(_folder, _folder / VIDEO)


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
    positions: Literal["tracking", "labels"]
    passes: list[Pass]


class Track(BaseModel):
    """One person or the ball. Lists have one item per frame, null where missing."""

    id: str
    team: Literal["Home", "Away"] | None
    role: Literal["player", "goalkeeper", "referee", "ball"]
    x: list[float | None]
    y: list[float | None]
    source: list[str | None]


class Moved(BaseModel):
    id: str = Field(pattern=r"^[HA]\d+$")
    x: FiniteFloat
    y: FiniteFloat


class Question(BaseModel):
    """A pass to `target`, or to the teammate `receiver_id`. Other players may be moved first."""

    frame: int
    passer_id: str = Field(pattern=r"^[HA]\d+$")
    target: tuple[FiniteFloat, FiniteFloat] | None = None
    receiver_id: str | None = Field(None, pattern=r"^[HA]\d+$")
    moved: list[Moved] = Field([], max_length=30)


class Answer(BaseModel):
    """`value` is in goals: chance x own threat there, minus the risk of giving the ball away there.

    `safety` runs from 1 to 99: the percentage of real passes that were no more likely to arrive.
    """

    model_config = ConfigDict(from_attributes=True)

    frame: int
    target: tuple[float, float]
    receiver_id: str | None
    offside: bool
    chance: float
    chance_low: float
    chance_high: float
    safety: int
    safety_low: int
    safety_high: int
    value: float
    value_low: float
    value_high: float
    threat_id: str | None
    threat_gap: float | None


class Scores(BaseModel):
    """What the model says about every real pass of a clip, in order."""

    real: list[Answer]
    suggested: list[list[Answer]]


class ControlQuestion(BaseModel):
    """Who would win the ball where, if `team` played it now? Players may be moved first."""

    frame: int
    team: Literal["Home", "Away"]
    moved: list[Moved] = Field([], max_length=30)


class Control(BaseModel):
    """Home's chance in percent for each cell, row by row. The first row is the bottom of the pitch."""

    columns: int
    rows: int
    home: list[int]
    offside: list[str]  # left out, because they may not receive the ball


class Page(StaticFiles):
    """The built page. Browsers must ask if it changed, or they may show an old one after an update."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


def create_app(clips: dict[str, Source], page: Path) -> FastAPI:
    app = FastAPI(title="Football Alternative Scenarios")
    app.add_middleware(GZipMiddleware, minimum_size=1000)

    def source(clip_id: str) -> Source:
        if clip_id not in clips:
            raise HTTPException(404, f"No clip called {clip_id!r}")
        return clips[clip_id]

    @cache
    def clip(clip_id: str) -> Clip:
        return load_clip(source(clip_id).folder)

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
            has_video=source(clip_id).video.exists(),
            positions="labels" if data.is_labels else "tracking",
            passes=[Pass(**row | {"to_id": row["to_id"] or None}) for row in data.events.to_dict("records")],
        )

    @app.get("/clips/{clip_id}/tracking")
    def tracking(clip_id: str) -> list[Track]:
        return tracks(clip(clip_id))

    @cache
    def engine(clip_id: str) -> WhatIf:
        return WhatIf(clip(clip_id))

    @app.post("/clips/{clip_id}/what-if")
    def what_if(clip_id: str, question: Question) -> Answer:
        """An imagined pass."""
        try:
            return Answer.model_validate(
                engine(clip_id).ask(
                    question.frame,
                    question.passer_id,
                    question.target,
                    question.receiver_id,
                    moved=places(question.moved),
                )
            )
        except WhatIfError as reason:
            raise HTTPException(422, str(reason)) from reason

    @app.post("/clips/{clip_id}/pitch-control")
    def pitch_control(clip_id: str, question: ControlQuestion) -> Control:
        try:
            home, offside = engine(clip_id).control(question.frame, question.team, places(question.moved))
        except WhatIfError as reason:
            raise HTTPException(422, str(reason)) from reason
        rows, columns = home.shape
        percent = (home * 100).round().astype(int).ravel().tolist()
        return Control(columns=columns, rows=rows, home=percent, offside=offside)

    @cache
    def saved(clip_id: str) -> Scores | None:
        path = source(clip_id).folder / SCORES
        return Scores.model_validate_json(path.read_text(encoding="utf-8")) if path.exists() else None

    @cache
    def real_pass(clip_id: str, index: int) -> Answer:
        if scores := saved(clip_id):
            return scores.real[index]
        return Answer.model_validate(engine(clip_id).real(index))

    @cache
    def suggested_passes(clip_id: str, index: int) -> list[Answer]:
        if scores := saved(clip_id):
            return scores.suggested[index]
        return [Answer.model_validate(found) for found in engine(clip_id).suggested(index)]

    @app.get("/clips/{clip_id}/passes/{index}/estimate")
    def estimate(clip_id: str, index: int) -> Answer:
        """The same estimate for a pass that was really played, without using its result."""
        if not 0 <= index < len(clip(clip_id).events):
            raise HTTPException(404, f"The clip has no pass {index}")
        return real_pass(clip_id, index)

    @app.get("/clips/{clip_id}/passes/{index}/suggested")
    def suggested(clip_id: str, index: int) -> list[Answer]:
        """The clearly safer passes that could have been played instead. The safest is first."""
        if not 0 <= index < len(clip(clip_id).events):
            raise HTTPException(404, f"The clip has no pass {index}")
        return suggested_passes(clip_id, index)

    @app.get("/clips/{clip_id}/video")
    def video(clip_id: str) -> FileResponse:
        path = source(clip_id).video
        if not path.exists():
            raise HTTPException(404, "This clip has no video. See README.md for how to cut it.")
        return FileResponse(path, media_type="video/mp4", headers={"Cache-Control": "public, max-age=86400"})

    if page.exists():
        app.mount("/", Page(directory=page, html=True))
    return app


def places(moved: list[Moved]) -> dict[str, tuple[float, float]]:
    return {player.id: (player.x, player.y) for player in moved}


def save_scores(folder: Path) -> int:
    """Score all real passes of the clip in `folder` and save them there. Gives their number."""
    engine = WhatIf(load_clip(folder))
    passes = range(len(engine.clip.events))
    scores = Scores(
        real=[Answer.model_validate(engine.real(i)) for i in passes],
        suggested=[[Answer.model_validate(found) for found in engine.suggested(i)] for i in passes],
    )
    text = scores.model_dump_json(indent=1)
    (folder / SCORES).write_text(text + "\n", encoding="utf-8", newline="\n")
    return len(passes)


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
