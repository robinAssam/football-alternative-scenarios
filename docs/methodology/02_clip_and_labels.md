# 2. Clip and labels

The dataset's own labels, converted to the [shared format](01_match_format.md), so that the page and the what-if can be
built before our own tracking exists. The same file later scores that tracking.

![The clip on a pitch](../images/clip.gif)

## The clip
SoccerTrack v2, match `117093`, first half, video frames 23976–24600: 25 seconds from 15:59.

[`find_clips.py`](../../scripts/find_clips.py) lists stretches without a stoppage, ranked by number of passes, and
marks moments when a team-mate further forward was open. This one was chosen because both teams have the ball and it
holds a real what-if: Away's #23 is open on the wing at 12.9 s and 15.7 s but is not used. At 17.6 s #8 tries that
side and loses the ball.

"Open" there is a rough distance rule for choosing a clip. It is not the pass model.

## Fetching only what is needed
The half is 3.3 GB of video and 2.7 GB of labels. Both files are in time order, so
[`dataset.py`](../../src/football_no_options/dataset.py) finds the clip's part with a binary search and reads only that.
No GPU notebook is needed for this step.

## What had to be converted
| Dataset | Shared format |
|---|---|
| Labels have y pointing towards the camera | y points away from it |
| `left` and `right` teams | Home is the team whose goalkeeper is at the left goal, so it attacks towards +x |
| Provider's events: x across the pitch, y along it, from 0 to 1 | x along, y across, in metres |
| Provider's events are seen from the acting team's side | Away's are rotated by 180° |
| Provider's clock is 1.04 s ahead of the video | Offset found by matching the two event files |

Conversion is in [`truth.py`](../../src/football_no_options/truth.py).

## Checks
- **Pass ends:** over eight clips, 68 completed passes end a median of about 1 m from their receiver, and 3.2 m at most.
  The validator now rejects anything over 5 m. Before Away was rotated, its passes ended at the wrong end of the pitch.
- **Video:** labels drawn over the first, middle and last frames sit on the right players, with matching shirt numbers
  and teams. This was checked by eye on three frames.
- **Players:** all 22 are present in all 625 frames.

## Limits of these labels
- **Positions are rounded to a grid of 1.05 × 0.68 m** by the provider. Players move in small jumps, so speeds need
  smoothing before the pass model uses them, and our tracking cannot be scored more finely than this.
- **The ball is not measured.** The dataset draws straight lines between events, so its rows are `interpolated`.
- **The label boxes in the video are only approximate** and often cover part of a player. Score positions in metres,
  not box overlap.
- **There are no referees** in the labels.
- **A failed pass has no intended receiver,** so `to_id` is empty.

## Reproduce
```bash
hf auth login                          # once, after accepting the dataset's terms
python scripts/find_clips.py           # list candidate clips
python scripts/build_clip.py --video   # write data/sample/ and cut the video to data/clips/
python scripts/plot_clip.py            # the GIF above; --frame 441 draws one moment
```
