# 7. The page on our own tracking

Written for the first clip. [Step 8](08_more_clips.md) has the other two.

The page now goes from video to what-if with positions we measured ourselves.

![The page on our own tracking: the safest suggested pass, from #99 to #64 in clip 2](../images/our_tracking.jpg)

A switch under the video shows the dataset's labels instead, for the same moment. The passes (who, when, to whom) still
come from the dataset in both.

## Changes to the tracking
**Hidden legs.** Some players seemed to jump 5 to 9 m. When someone runs in front of a player, the box ends at the
waist, and the waist was taken for the feet. If less than 70% of a player's usual height is in the box and someone covers
the bottom of it, the feet are now placed from the head and the player's height. In the 31 boxes this moved, the typical
distance to the label fell from 3.1 to 1.3 m (on a flat pitch, see [step 6](06_tracking.md)). The 70% was chosen by that comparison:
above it, a hidden leg cannot be told from a crouch.

**The ball.** It now has a position in every frame: 433 detected, 14 placed by hand and 178 on straight lines between
those. By hand are the long kick from #99 to #18, where the ball's shadow shows the spot on the ground, a dribble by #15,
and the start, where it lies still.

## The range
The range repeats the calculation with every position shifted by a typical error. That error is now larger:

| Typical error per axis | Labels | Our tracking |
|---|---|---|
| Position | 0.15 m | 0.6 m |
| Speed | 0.2 m/s | 0.3 m/s |

Ours comes from comparing our tracking with the labels after smoothing (`scripts/measure_tracking_error.py`). They differ
by 1.35 m per axis, of which 1.22 m is a steady shift for each player and 0.6 m varies. Only the varying part is used, because
neighbours share most of the shift and it hardly changes a pass. **The range therefore does not cover the steady shift.**

## Does it change the answers?
The nine real passes, scored from both sets of positions:

| Pass | Our tracking | Labels |
|---|---|---|
| #99 → #18, the long kick | 68% (52–78%) | 73% (69–77%) |
| The other eight | 93–99% | 94–99% |

Those eight differ by one point at most. So on this clip the page gives nearly the same answers without the labels'
positions. Nine passes, most of them easy, are too few to say so in general.

## Limits
- In 46 player-frames (0.3%) someone still moves faster than 9 m/s. Ten are #6 sprinting, which looks real. Most of the rest
  have someone passing in front.
- #7 is missing in the first 9 frames and the last 3, hidden behind another player.
- Dark dots without a number include people on the touchline who may not be officials.
- The limits of [step 6](06_tracking.md#limits) still hold: rules adjusted on this clip, passes and 13 shirt numbers from the
  dataset.

## Checks
In headless Edge: clicking a teammate and a spot, dragging, the keyboard, a narrow window, and switching positions both
paused and playing all worked, with no errors. The pitch showed the video's frame in all 99 pictures measured.
