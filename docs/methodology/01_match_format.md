# 1. Shared match format

Every step reads and writes the same three files, so the page and the what-if engine cannot tell whether positions
came from the dataset's labels or from our own tracking. The code is in
[`schema.py`](../../src/football_no_options/schema.py).

## Coordinates
Metres, origin on the centre spot, +y upwards, Home attacking towards +x: the same as `spearman-pitch-control`.

## Files
**`clip.json`**

| Field | Meaning |
|---|---|
| `match_id`, `half`, `start_time_s` | Where the clip is in the source video |
| `fps`, `pitch_length`, `pitch_width` | Frame rate, and pitch size in metres |
| `home_side` | What the dataset calls the team we name Home: `left` or `right` |
| `credit` | Data credit, shown wherever the clip is shown |
| `model_versions` | Models that produced the positions; empty for dataset labels |

**`tracking.csv`**: `frame`, `time_s`, `track_id`, `team`, `role`, `x`, `y`, `source`, `confidence`

**`events.csv`**: `start_frame`, `end_frame`, `team`, `from_id`, `to_id`, `end_x`, `end_y`, `completed`.
`to_id` is the intended receiver. It may be empty only if the pass failed. A completed pass must end within 5 m of its
receiver.

`source` is `detected`, `interpolated`, `manual`, or `label` for positions that come from a dataset.

## Two kinds of check
- **Structure**, when reading: missing files or columns, or text where a number belongs. Stops at once.
- **Football**, in `validate`: lists every problem, so a clip can be fixed in one go. `save_clip` refuses to write a
  clip that fails.

## Choices worth knowing
- **A player may be missing from some frames.** Tracking has gaps, so the goalkeeper rule applies to the clip, not to
  each frame: exactly one goalkeeper per team.
- **Goalkeepers reveal a swapped direction.** Each goalkeeper's average position must be in their own half. This
  catches a mix-up of the dataset's ambiguous `left` and `right`. It could wrongly reject a clip in which a goalkeeper
  spends most of the time upfield.
- **Ids have no underscore,** because `spearman-pitch-control` splits column names such as `Home_7_x` on it.
- **Positions up to 5 m outside the pitch are allowed,** because players and the ball do leave it.
