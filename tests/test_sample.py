"""The committed sample clip, and drawing it."""

from pathlib import Path

from football_no_options.plotting import save_animation, save_image
from football_no_options.schema import load_clip, validate

SAMPLE = Path(__file__).parents[1] / "data" / "sample"


def test_sample_is_valid_and_complete():
    clip = load_clip(SAMPLE)
    assert validate(clip) == []
    assert clip.tracking["frame"].nunique() == 625
    assert (clip.tracking[clip.tracking["team"] != ""].groupby("frame").size() == 22).all()
    assert len(clip.events) == 9


def test_sample_can_be_drawn(tmp_path):
    clip = load_clip(SAMPLE)
    save_image(clip, 400, tmp_path / "frame.png")
    clip.tracking = clip.tracking[clip.tracking["frame"] < 20]
    save_animation(clip, tmp_path / "clip.gif")
    assert (tmp_path / "frame.png").stat().st_size > 10_000
    assert (tmp_path / "clip.gif").read_bytes()[:3] == b"GIF"
