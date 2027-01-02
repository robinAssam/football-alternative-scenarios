# 9. Videos from other cameras

Everything so far was built on one kind of picture: a fixed panorama of the whole pitch, 4096 by 1080. Most match videos
change camera, size and speed. This step gets such a video ready to be tracked.

Code: [`shots.py`](../../src/football_no_options/vision/shots.py) and
[`prepare_video.py`](../../scripts/prepare_video.py).

## The steps
1. **Cut it into shots.** A cut is a sudden change in which colours the picture has. A camera that turns quickly moves the
   colours around, but keeps most of them. Shots under 2 seconds are dropped.
2. **Keep the views from above.** Each shot is looked at every 2 seconds. A look counts if at least 6 people stand on grass,
   they are small in the picture, and the camera is at least 4 m up. The longest stretch of such looks is kept. One bad look
   in between is allowed, because a fast turn blurs the players.
3. **Save each one** at 25 pictures a second, which the tracking expects, at most 30 seconds long.
4. **Choose the tile size.** The detector sees every tile at one size, so small players need small tiles. Rows of tiles now
   cover pictures of any shape.

## How high is the camera?
People on the ground have nearly the same size in reality. In the picture, they grow towards the bottom: quickly when the
camera is low, slowly when it is high. That gives the height of the camera without knowing anything about the pitch.

On the first video, shots from the ground came out at 1 to 2 m and shots from a stand at 9 m or more. The first rule
tried, how far apart people's feet are in the picture, let two shots from the ground through.

## Results
Six videos went through without changing the code between them. The shots were checked by eye.

| Video | Size, pictures a second | Shots | Kept | Right? |
|---|---|---|---|---|
| Stadium highlights, in daylight | 1280 × 720, 30 | 32 | 9 | None from the ground. Seven show play, one a line-up, one the whole stadium. One short view between two graphics was missed |
| University match at night, one turning camera | 1920 × 1080, 30 | 1 | 27 of its 40 seconds | Yes |
| Village match, filmed from the ground | 1920 × 1080, 24 | 13 | 0 | Yes |
| Players and a celebration, filmed from the ground | 1920 × 1080, 60 | 1 | 0 | Yes, but its shots blend into each other and were not separated |
| Upright phone video on a hard court | 1080 × 1920, 30 | 6 | 0 | Yes |
| An interview beside a match | 3840 × 2160, 120 | 1 | 0 | Yes |

Only two of the six have anything to keep, so they say more about what is rightly left out than about what is kept. The rules
were set on the first, and changed once more after the fourth.

It takes 1 to 4 minutes per video on a laptop. Where players are about 20 pixels high, smaller tiles found 24 people in one
picture instead of 12, and take about 15 seconds per picture instead of 4.

## Goalkeepers
The goalkeeper is whoever stands nearest their own goal. On a new ground that picked people who stood *behind* the goal
line, at both ends. Now only people on the pitch count, and nobody is named when no one is within 30 m of the goal line,
because then the goal is probably out of view. Both goalkeepers on that ground are now right, and the three clips did not change.
The rule was fixed on that ground, so this is not a test result.

## Limits
- **The shots are not on the 2D pitch yet.** [Part 10](10_moving_camera.md) finds the camera, which can turn and zoom here, but
  the tracking does not use it yet.
- **Kept does not mean useful.** A line-up before kick-off, seen from above, is kept. So are replays.
- **Two views from above that blend into each other are kept as one shot.** Only sudden cuts are found. Looking for blends
  was tried, but it also split good shots where the camera turned slowly in the dark.
- **Fast, blurred turns lose players**, most of all in the dark.
- **Grass has to look green.** Snow and very dry pitches have not been tried.
- Few videos were tried, and the limits above were chosen while looking at one of them.

## Run it
```bash
python scripts/prepare_video.py match.mp4 --output data/raw/mine
python scripts/detect_people.py --clip data/raw/mine/shot-3
```
`data/raw` is never committed.
