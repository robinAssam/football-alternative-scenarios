# 10. Finding the pitch with a moving camera

The three clips on the site come from a camera that never moves, so its place was worked out once, from points marked by
hand. In most match videos the camera turns and zooms. This step finds the pitch in every frame of such a shot, and says
so when it is not sure.

Code: [`find_pitch.py`](../../src/football_no_options/vision/find_pitch.py),
[`turning.py`](../../src/football_no_options/vision/turning.py),
[`markings.py`](../../src/football_no_options/vision/markings.py) and the script
[`find_pitch.py`](../../scripts/find_pitch.py).

## The steps
1. **Find markings.** Two models look at about four pictures a second. One knows 57 points, such as the corner of a box.
   The other knows 23 lines.
2. **Follow the movement.** Things that stand still, such as the stands and the lines, show how the picture moves from one
   frame to the next. Scoreboards are left out, because they stay put while the picture moves.
3. **Solve the whole shot together.** One picture often shows too little. But the camera stays in one spot and the pitch
   keeps its size, so those are shared by all pictures. Only the direction and zoom change, and the movement ties each
   picture to the next. That fills in pictures without any markings.
4. **Decide whether to trust it.** At least a quarter of the pictures must show 6 or more points, two thirds of all points
   must land within 10 pixels of where the answer puts them, and no more than 2 seconds may pass without one that does. If
   not, the script asks for points marked by hand.

## Results
**Where the truth is known.** Turning and zooming views were cut out of two of the panoramas, 40 pictures each. The middle
error is between 0.5 and 0.6 m, and the worst picture is 0.7 m off.

**On real video.** All ten shots that [part 9](09_any_video.md) kept, from two videos, went through the script. Eight
pictures of each were checked by eye, with the found pitch drawn on them.

| Shots | The script says | By eye |
|---|---|---|
| Three high views from the side or a corner | Sure | Right |
| Three views from behind a goal | Sure | Right, with lines up to about a metre off in a few pictures |
| Close behind a goal, zooming in | Not sure | Wrong |
| The whole stadium from high up | Not sure | The halfway line is about right, the penalty boxes are not |
| University match at night, 10 seconds | Not sure | Right near the penalty box, wrong at the halfway line and at the end |
| A line-up before kick-off | No pitch found | There is almost nothing to see |

At first the script was sure of the night match. Its last 3 seconds were a guess, which the averages did not show. The
rule about 2 seconds was added because of it, so that row is not a test of the rule.

## What was learned
- **The models mix up the two ends of the pitch.** From any side, one goal looks like the other. In one of the simulated
  shots 57 of 325 points had the name of the same marking at the other end, and the answer was up to 7 m off. Now a found
  marking may be either one, and the camera's fixed spot decides which. That brought the error down to 0.7 m.
- **The lines model is worth its time.** In most shots the answer hardly changes without it. In one trial, leaving out three
  lines moved players by 41 m.
- **A quick solver that stops early looks fine and is not.** The first version used a shortcut that had not settled after
  400 tries. The exact method settles in 11 to 37, and is quicker.
- **The size of the pitch is hard to see.** With one goal in view, wrong markings pulled the length down to 90 m in shots of
  a pitch that others showed as 105 m. It now stays close to 105 by 68 unless markings far apart say otherwise.

## Limits
- **The tracking does not use this yet.** The next step is to follow players with a camera for each frame.
- **With one goal in view, distances from that goal are good, but those from the halfway line depend on the length of the
  pitch**, which is then mostly assumed. On a pitch of another length, the far side is metres off.
- **Night matches with fast, blurred turns do not work** without points marked by hand.
- **The limits for trust were chosen on these same shots**, so they still have to be tested on new videos.
- **The last frame of a shot can belong to the next one**, through rounding in part 9. The camera of the last few frames is
  then wrong. It happened in two of the ten shots.
- **The camera must stay in one spot.** Cameras on a rail, a wire or a drone are not handled.
- **The pitch is taken as flat**, and lenses that bend straight lines are not corrected.
- It is slow: about 6 seconds per picture that the models look at, on a laptop.

## Run it
```bash
python scripts/find_pitch.py data/raw/mine/shot-3
python scripts/find_pitch.py data/raw/mine/shot-3 --click
```
The first writes `pitch.json`, with the camera of every frame, and `pitch.jpg`, to check by eye. The second opens a window to
mark points first: click a marking in the picture, then the same one on the drawn pitch.

The models are the multi-view weights of [PnLCalib](https://github.com/mguti97/PnLCalib) by Marc Gutiérrez-Pérez and Antonio
Agudo ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), converted to ONNX. They are not included: the script
expects them as `data/models/pitch/points.onnx` and `lines.onnx`. Only the weights are used. The solver is our own.
