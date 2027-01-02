import numpy as np
import pytest

from football_no_options.vision.find_pitch import fit_view, movement
from football_no_options.vision.markings import LINES, POINT_TWINS, POINTS, outline, resize
from football_no_options.vision.turning import VIEW, Seen, Shot, TurningCamera, solve_shot, to_pixels

NOTHING = {"points": np.zeros((0, 4)), "lines": np.zeros((0, 6)), "moves": np.zeros((0, 5))}


def turning(spot, pans, focal=1100, tilt=0.2):
    """The cameras of a shot that turns, a row per picture. `pans` in degrees."""
    return np.array([[np.log(focal), *spot, np.radians(pan), tilt, 0.0] for pan in pans])


def visible(cameras, extra=(0, 0), seed=0):
    """The points that these cameras see, half a pixel off, as rows for `Seen`."""
    rows, places = [], resize(POINTS, np.array(extra))
    for picture in range(len(cameras)):
        pixels = to_pixels(cameras, np.full(len(places), picture), places)
        inside = ((pixels > 0) & (pixels < VIEW)).all(axis=1)
        marking = np.flatnonzero(inside)
        rows.append(np.c_[np.full(len(marking), picture), marking, pixels[inside]])
    rows = np.concatenate(rows)
    rows[:, 2:] += np.random.default_rng(seed).normal(0, 0.5, (len(rows), 2))
    return rows


def followed(cameras):
    """How places in each picture move to the next, from ground that both see."""
    rows, ground = [], np.array([(x, y, 0) for x in range(-50, 51, 5) for y in range(-30, 31, 5)], float)
    for picture in range(len(cameras) - 1):
        now, later = (to_pixels(cameras, np.full(len(ground), picture + k), ground) for k in (0, 1))
        inside = ((now > 0) & (now < VIEW) & (later > 0) & (later < VIEW)).all(axis=1)
        rows.append(np.c_[np.full(inside.sum(), picture), now[inside], later[inside]])
    return np.concatenate(rows)


def furthest_off(shot, cameras, extra=(0, 0)):
    """Metres between the found and the real place of pixels on the pitch, at worst."""
    frames = list(range(len(cameras)))
    found = TurningCamera.between(shot, frames, *VIEW)
    real = TurningCamera(cameras, np.array(extra), *VIEW, sure=True)
    pixels = np.array([(u, v) for u in (100, 480, 860) for v in (300, 500)], float)
    worst = 0
    for frame in frames:
        at = np.full(len(pixels), frame)
        right = real.to_pitch(pixels, at)
        on_pitch = (np.abs(right) < [52, 34]).all(axis=1)
        off = np.linalg.norm(found.to_pitch(pixels, at) - right, axis=1)[on_pitch]
        worst = max(worst, off.max(initial=0))
    return worst


@pytest.mark.parametrize("spot, middle", [((5, -70, 20), 30), ((95, 2, 22), -90)])
def test_finds_the_camera_from_the_side_and_from_behind_a_goal(spot, middle):
    cameras = turning(spot, np.linspace(middle - 8, middle + 8, 5))
    shot = solve_shot(Seen(5, visible(cameras), NOTHING["lines"], followed(cameras), np.zeros((0, 4))))
    assert shot.sure and shot.near == 1
    assert furthest_off(shot, cameras) < 1


def test_a_marking_with_the_wrong_name_does_not_bend_the_answer():
    cameras = turning((5, -70, 20), np.linspace(20, 35, 5))
    points = visible(cameras)
    points[3, 1] = 0
    shot = solve_shot(Seen(5, points, NOTHING["lines"], followed(cameras), np.zeros((0, 4))))
    assert furthest_off(shot, cameras) < 1


def test_markings_named_after_the_other_end_are_put_right():
    cameras = turning((5, -70, 20), np.linspace(20, 40, 7))
    points = visible(cameras)
    mixed = np.isin(points[:, 0], [2, 3]) & (np.abs(POINTS[points[:, 1].astype(int), 0]) > 30)
    points[mixed, 1] = POINT_TWINS[points[mixed, 1].astype(int)]
    shot = solve_shot(Seen(7, points, NOTHING["lines"], followed(cameras), np.zeros((0, 4))))
    assert mixed.sum() > 5 and shot.near == 1
    assert furthest_off(shot, cameras) < 1


def test_pictures_without_markings_are_filled_in_from_the_movement():
    cameras = turning((5, -70, 20), np.linspace(15, 40, 7))
    points = visible(cameras)
    points = points[~np.isin(points[:, 0], [2, 3])]
    shot = solve_shot(Seen(7, points, NOTHING["lines"], followed(cameras), np.zeros((0, 4))))
    assert furthest_off(shot, cameras) < 1


def test_asks_for_help_when_little_is_seen_and_trusts_clicks():
    cameras = turning((5, -70, 20), np.linspace(20, 35, 10))
    points, moves = visible(cameras), followed(cameras)
    few = np.concatenate([points[points[:, 0] == 0][:7], points[points[:, 0] == 5][:2]])
    shot = solve_shot(Seen(10, few, NOTHING["lines"], moves, np.zeros((0, 4))))
    assert not shot.sure
    clicks = np.concatenate([points[points[:, 0] == picture][:7] for picture in (0, 9)])
    shot = solve_shot(Seen(10, NOTHING["points"], NOTHING["lines"], moves, clicks))
    assert shot.sure
    assert furthest_off(shot, cameras) < 2
    assert solve_shot(Seen(10, **NOTHING, clicks=np.zeros((0, 4)))) is None


def test_is_not_sure_when_the_end_is_a_guess():
    cameras = turning((5, -70, 20), np.linspace(20, 35, 15))
    points, moves = visible(cameras), followed(cameras)
    early = points[points[:, 0] < 6]
    shot = solve_shot(Seen(15, early, NOTHING["lines"], moves[moves[:, 0] < 6], np.zeros((0, 4))))
    assert shot.near == 1 and not shot.sure


def test_lines_help_to_find_the_camera():
    cameras = turning((5, -70, 20), [30, 32])
    rows = []
    for picture in range(2):
        for marking in (0, 1, 2, 3, 4, 5, 13, 15):
            places = np.linspace(*LINES[marking], 200)
            pixels = to_pixels(cameras, np.full(200, picture), places)
            inside = pixels[((pixels > 0) & (pixels < VIEW)).all(axis=1)]
            if len(inside) > 20:
                rows.append([picture, marking, *inside[0], *inside[-1]])
    points = visible(cameras)
    points = np.concatenate([points[points[:, 0] == picture][:3] for picture in range(2)])
    shot = solve_shot(Seen(2, points, np.array(rows), followed(cameras), np.zeros((0, 4))))
    assert furthest_off(shot, cameras) < 2


def test_cameras_between_pictures_and_a_saved_file(tmp_path):
    cameras = turning((5, -70, 20), [20, 32])
    camera = TurningCamera.between(Shot(cameras, np.array([-3.0, 1.0]), 1, True), [0, 6], 1920, 1080)
    assert np.degrees(camera.cameras[:, 4]) == pytest.approx([20, 22, 24, 26, 28, 30, 32])
    camera.save(tmp_path / "pitch.json")
    again = TurningCamera.load(tmp_path / "pitch.json")
    assert again.pitch == (102, 69) and again.sure
    pixels, frames = np.array([[200.0, 700], [960, 900]]), np.array([1, 5])
    assert again.to_pitch(pixels, frames) == pytest.approx(camera.to_pitch(pixels, frames), abs=0.02)
    assert np.isnan(again.to_pitch(np.array([[960.0, -900]]), np.array([0]))).all()
    # A place on the ground lands on the pixel it came from, in a picture twice the size.
    place = np.r_[again.to_pitch(pixels[:1], frames[:1])[0], 0]
    assert to_pixels(again.cameras, frames[:1], place[None])[0] * 2 == pytest.approx(pixels[0], abs=0.01)


def test_markings_lie_on_the_drawn_pitch():
    for extra in (np.zeros(2), np.array([-8.0, 4.0])):
        drawn = np.concatenate(outline(extra))
        for point in resize(POINTS, extra)[[0, 1, 4, 8, 30, 33, 37, 45, 50]]:
            assert np.linalg.norm(drawn - point, axis=1).min() < 1.5 or point[1] == 0


def test_fits_any_shape_of_picture():
    upright = fit_view(np.full((1920, 1080, 3), 200, np.uint8))
    assert upright.shape == (540, 960, 3)
    assert upright[270, 480, 0] == 200 and upright[270, 100, 0] == 0


def test_follows_the_movement_of_the_picture():
    rough = np.random.default_rng(0).integers(0, 255, (80, 130)).astype(np.uint8)
    wide = np.kron(rough, np.ones((8, 8), np.uint8))
    grey = {frame: wide[20:560, 10 + 3 * frame : 970 + 3 * frame] for frame in (0, 2, 4, 6)}
    moves = movement(grey, [0, 6], None)
    assert len(moves) > 40
    assert moves[:, 3:] - moves[:, 1:3] == pytest.approx(np.tile([-18, 0], (len(moves), 1)), abs=0.3)
    blank = {0: grey[0], 2: np.zeros_like(grey[0]), 4: grey[4]}
    assert len(movement(blank, [0, 4], None)) == 0
