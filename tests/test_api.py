import pytest
from fastapi.testclient import TestClient

from football_no_options.api import CLIPS, PAGE, SCORES, Scores, Source, create_app
from football_no_options.schema import load_clip, save_clip
from football_no_options.what_if import WhatIf


@pytest.fixture
def folder(clip, tmp_path):
    gap = (clip.tracking["track_id"] == "H5") & (clip.tracking["frame"] == 3)
    clip.tracking = clip.tracking[~gap]
    save_clip(clip, tmp_path / "clip")
    return tmp_path / "clip"


@pytest.fixture
def client(folder, tmp_path):
    return TestClient(create_app({"test": Source(folder, folder / "video.mp4")}, page=tmp_path / "no-page"))


def test_details(client):
    data = client.get("/clips/test").json()
    assert (data["frames"], data["fps"], data["has_video"]) == (50, 25, False)
    assert data["credit"] == "Invented data for tests"
    assert [(p["from_id"], p["to_id"], p["completed"]) for p in data["passes"]] == [
        ("H4", "H7", True),
        ("H7", None, False),
    ]


def test_tracking_has_one_value_per_frame(client):
    tracks = {t["id"]: t for t in client.get("/clips/test/tracking").json()}
    assert len(tracks) == 24
    assert all(len(t[name]) == 50 for t in tracks.values() for name in ("x", "y", "source"))
    assert tracks["H5"]["x"][2:5] == [-19.992, None, -19.984]
    assert tracks["H5"]["source"][3] is None
    assert (tracks["ball"]["team"], tracks["H1"]["role"]) == (None, "goalkeeper")


def test_video_can_be_read_in_parts(client, folder):
    assert client.get("/clips/test/video").status_code == 404
    (folder / "video.mp4").write_bytes(bytes(range(100)))
    assert client.get("/clips/test").json()["has_video"] is True
    part = client.get("/clips/test/video", headers={"Range": "bytes=10-19"})  # needed for seeking
    assert part.status_code == 206
    assert part.content == bytes(range(10, 20))


def test_the_sample_has_our_tracking_and_the_labels():
    client = TestClient(create_app(CLIPS, PAGE))
    ours, labels = (client.get(f"/clips/{name}").json() for name in ("sample", "sample-labels"))
    assert (ours["positions"], labels["positions"]) == ("tracking", "labels")
    assert ours["frames"] == labels["frames"]
    assert ours["passes"] == labels["passes"]
    for clip_id in ("sample", "sample-labels"):
        answer = client.get(f"/clips/{clip_id}/passes/1/estimate").json()
        assert answer["receiver_id"] == "A18"
        assert client.get(f"/clips/{clip_id}/passes/6/suggested").json()[0]["receiver_id"] == "A6"
    assert client.get("/clips/sample/passes/0/suggested").json() == []
    assert client.get("/clips/sample/passes/99/suggested").status_code == 404


@pytest.mark.parametrize("name", [name for name in CLIPS if not name.endswith("-labels")])
def test_every_clip_is_complete(name):
    client = TestClient(create_app(CLIPS, PAGE))
    ours, labels = (client.get(f"/clips/{i}").json() for i in (name, f"{name}-labels"))
    assert (ours["positions"], labels["positions"]) == ("tracking", "labels")
    assert ours["passes"] == labels["passes"]
    assert ours["frames"] == labels["frames"] == 625
    assert ours["has_video"]
    for index in range(len(ours["passes"])):
        assert client.get(f"/clips/{name}/passes/{index}/estimate").status_code == 200


@pytest.mark.parametrize("path", ["", "/tracking", "/video"])
def test_unknown_clip(client, path):
    assert client.get(f"/clips/other{path}").status_code == 404


def test_page_is_served_once_built(folder, tmp_path):
    (tmp_path / "dist").mkdir()
    (tmp_path / "dist" / "index.html").write_text("<p>page</p>")
    client = TestClient(create_app({"test": Source(folder, folder / "video.mp4")}, page=tmp_path / "dist"))
    first = client.get("/")
    assert "page" in first.text
    # The browser asks every time, and is only sent the page again if it changed.
    assert first.headers["cache-control"] == "no-cache"
    assert client.get("/", headers={"If-None-Match": first.headers["etag"]}).status_code == 304
    assert client.get("/clips/test").status_code == 200


@pytest.mark.parametrize("name", CLIPS)
def test_saved_scores_match_the_clip_and_the_model(name):
    """If this fails after a change to a clip or the model, run scripts/score_passes.py."""
    folder = CLIPS[name].folder
    saved = Scores.model_validate_json((folder / SCORES).read_text(encoding="utf-8"))
    engine = WhatIf(load_clip(folder))
    assert len(saved.real) == len(saved.suggested) == len(engine.clip.events)
    for index, real in enumerate(saved.real):
        assert flat(real) == pytest.approx(flat(engine.real(index)), abs=1e-6)
    index = next((i for i, found in enumerate(saved.suggested) if found), 0)
    for ours, theirs in zip(saved.suggested[index], engine.suggested(index), strict=True):
        assert flat(ours) == pytest.approx(flat(theirs), abs=1e-6)


def flat(answer) -> dict:
    """An answer without lists inside, which `approx` cannot compare."""
    if answer is None:
        return {}
    values = dict(vars(answer))
    values["x"], values["y"] = values.pop("target")
    return values
