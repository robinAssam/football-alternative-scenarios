from dataclasses import replace

import numpy as np
import pytest

from football_no_options.vision.detect import PANORAMA, ROWS, SMALLEST_TILE, rows_for
from football_no_options.vision.shots import (
    FPS,
    LOWEST_CAMERA,
    Look,
    Shot,
    VideoError,
    camera_height,
    cut,
    find_shots,
    judge,
    look_at,
    moments,
    open_video,
    small_pictures,
    wide_part,
)

WIDE, CLOSE = Look(12, 0.1, 15.0, 60.0), Look(8, 0.5, 15.0, 400.0)
LOW, EMPTY = Look(12, 0.1, 1.5, 60.0), Look(0, 0.0, 0.0, 0.0)


def plain(colour, count):
    return [np.full((36, 64, 3), colour, np.uint8)] * count


def seen_from(height, distances, focal=1000, horizon=200):
    """Boxes of people 1.8 m tall, seen by a level camera."""
    feet = horizon + focal * height / distances
    tall = focal * 1.8 / distances
    middle = np.linspace(100, 1100, len(distances))
    return np.c_[middle - tall / 5, feet - tall, middle + tall / 5, feet, np.full(len(distances), 0.9)]


def test_shots_are_cut_where_the_picture_changes():
    pictures = plain((40, 160, 60), 75) + plain((200, 30, 30), 10) + plain((40, 160, 60), 60)
    assert [(s.start, s.end) for s in find_shots(pictures, 25)] == [
        (0, 75),
        (85, 145),
    ]  # the middle is too short


def test_a_turning_camera_is_not_a_cut():
    field = np.random.default_rng(1).integers(0, 255, (36, 400, 3), dtype=np.uint8)
    pictures = [field[:, 4 * i : 4 * i + 64] for i in range(80)]
    assert len(find_shots(pictures, 25)) == 1


@pytest.mark.parametrize("height", [1.5, 6.0, 20.0])
def test_camera_height_follows_from_peoples_sizes(height):
    boxes = seen_from(height, np.linspace(30, 80, 10))
    boxes[3, 1] -= 30  # one wrong box
    assert camera_height(boxes[:, 3] - boxes[:, 1], boxes[:, 3]) == pytest.approx(height, rel=0.15)


def test_a_view_from_a_stand_is_wide_and_one_from_the_ground_is_not():
    grass = np.full((720, 1280, 3), (60, 160, 50), np.uint8)
    far = np.linspace(30, 80, 10)
    assert look_at(grass, seen_from(15, far)).wide
    low = look_at(grass, seen_from(1.5, far))
    assert low.people == 10 and low.camera < LOWEST_CAMERA and not low.wide


def test_people_off_the_grass_do_not_count():
    seats = np.full((720, 1280, 3), (120, 120, 130), np.uint8)
    assert look_at(seats, seen_from(15, np.linspace(30, 80, 10))).people == 0


def test_why_a_shot_is_left_out():
    assert Shot(0, 50, (WIDE, WIDE), wide=True).verdict == "kept"
    assert "short" in Shot(0, 50, (WIDE, WIDE)).verdict
    assert "close" in Shot(0, 50, (CLOSE, CLOSE)).verdict
    assert "low" in Shot(0, 50, (LOW, LOW)).verdict
    assert "few" in Shot(0, 50, (EMPTY, EMPTY)).verdict


def look_every_two_seconds(*looks):
    return [replace(look, frame=25 + 50 * i) for i, look in enumerate(looks)]


def test_a_shot_is_narrowed_to_its_view_from_above():
    shot = Shot(0, 300)
    assert moments(shot, 25) == [25, 75, 125, 175, 225, 275]
    whole = wide_part(shot, look_every_two_seconds(WIDE, WIDE, CLOSE, WIDE, WIDE, WIDE), 25)
    assert whole.wide and (whole.start, whole.end) == (0, 300)  # one bad look does not matter
    end = wide_part(shot, look_every_two_seconds(CLOSE, CLOSE, EMPTY, WIDE, WIDE, WIDE), 25)
    assert end.wide and (end.start, end.end) == (175, 300)
    none = wide_part(shot, look_every_two_seconds(CLOSE, CLOSE, WIDE, CLOSE, CLOSE, CLOSE), 25)
    assert not none.wide and (none.start, none.end) == (0, 300)


def test_a_long_shot_does_not_get_endless_looks():
    assert len(moments(Shot(0, 25 * 600), 25)) == 15


@pytest.mark.parametrize("size", [(1280, 720), (1920, 1080), (3840, 2160), (1080, 1920), (768, 576)])
@pytest.mark.parametrize("person", [20, 60, 200])
def test_tiles_cover_every_picture(size, person):
    rows = rows_for(*size, person)
    assert rows[0][0] == 0 and rows[-1][0] + rows[-1][1] == size[1]
    assert all(a + tile >= b for (a, tile), (b, _) in zip(rows, rows[1:], strict=False))
    assert all(min(SMALLEST_TILE, *size) <= tile <= min(size) for _, tile in rows)


def test_the_panorama_keeps_its_one_row():
    assert rows_for(*PANORAMA, 30) == ROWS


def write_video(path, size, count, fps=50):
    import cv2

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for _ in range(count):
        writer.write(np.full((size[1], size[0], 3), (50, 160, 60), np.uint8))
    writer.release()


def test_a_shot_is_cut_at_the_tracking_speed(tmp_path):
    pytest.importorskip("imageio_ffmpeg")
    write_video(tmp_path / "a.mp4", (640, 480), 150)
    video = open_video(tmp_path / "a.mp4")
    assert (video.fps, video.width, video.height) == (50, 640, 480)
    assert cut(video, Shot(50, 150), tmp_path / "out" / "video.mp4") == 50
    assert open_video(tmp_path / "out" / "video.mp4").fps == FPS
    assert len(list(small_pictures(tmp_path / "out" / "video.mp4"))) == 50


def test_every_look_is_at_its_own_frame(tmp_path):
    write_video(tmp_path / "a.mp4", (640, 480), 200)
    video = open_video(tmp_path / "a.mp4")
    boxes = np.array([[10.0, 10, 30, 60, 0.9]])
    judged = judge(video, [Shot(0, 100), Shot(100, 200)], lambda picture: boxes)
    assert [[look.frame for look in shot.looks] for shot in judged] == [[25, 75], [125, 175]]
    assert all(look.people == 1 for shot in judged for look in shot.looks)


def test_unusable_videos_are_refused_with_a_reason(tmp_path):
    (tmp_path / "notes.mp4").write_text("not a video")
    with pytest.raises(VideoError, match="could not be read"):
        open_video(tmp_path / "notes.mp4")
    write_video(tmp_path / "small.mp4", (320, 240), 5)
    with pytest.raises(VideoError, match="240 pixels high"):
        open_video(tmp_path / "small.mp4")
