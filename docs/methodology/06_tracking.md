# 6. Video to positions

Find everyone in the sample's video, follow them, split the teams, and place them on the pitch in metres.

![Our tracking on the video, a close-up around the ball, and the same moment on the pitch](../images/tracking.jpg)

Code: [`vision/`](../../src/football_no_options/vision). Everything here runs on the laptop, without a graphics card: the
detector runs through ONNX Runtime. Windows Smart App Control blocks PyTorch, and stays on.

## The steps
1. **Find people and the ball.** RF-DETR medium, as trained on everyday photos (COCO), on eight overlapping tiles per
   frame. About 4.5 seconds per frame: 46 minutes for the 25-second clip.
   A second model can find the ball instead ([below](#a-model-for-the-ball)).
2. **Follow them.** ByteTrack, then every track is cut where its player overlaps someone, and the pieces are joined again
   by movement and shirt colour together ([step 8](08_more_clips.md)).
3. **Teams.** The middle shirt colour over a whole track, grouped by likeness. The two most common shirts are the teams.
4. **To metres.** A camera model fitted to the dataset's 65 marked points. Feet are the bottom centre of each box, or
   worked out from the player's height when someone hides them ([step 7](07_our_tracking.md)).
5. **Clean up.** Positions are smoothed over 0.36 s. Gaps up to 0.5 s are filled and marked `interpolated`.
6. **Corrections by hand**, in [`117093.yaml`](../../data/corrections/117093.yaml).

## The pitch is not flat
Pitches are built higher in the middle so that rain runs off. Letting the fit choose the height gave 29 cm, and a
smaller error on marks held out of the fit:

| Error on held-out marks | Median | 90% | Worst |
|---|---|---|---|
| Flat pitch | 0.28 m | 0.70 m | 1.61 m |
| **Domed pitch (used)** | **0.18 m** | **0.45 m** | **0.96 m** |

## Accuracy
For the first clip, compared with the dataset's labels on all 625 frames. "Before" is fully automatic. The other clips are in
[step 8](08_more_clips.md).

| | Target | Before | After | Before, flat pitch | After, flat pitch |
|---|---|---|---|---|---|
| Players within 2 m of their label | 95% | **61.5%** | 61.5% | 91.1% | 91.1% |
| Players within 4 m | | 99.2% | 99.2% | 99.8% | 99.8% |
| Median distance | 1.0 m | **1.61 m** | 1.61 m | 0.83 m | 0.83 m |
| 95% within | 2.5 m | **3.23 m** | 3.23 m | 2.36 m | 2.36 m |
| Id swaps | 0 after | 0 | 0 | 0 | 0 |
| Tracks on the right team | 100% after | 100% | 100% | 100% | 100% |

**The position targets are missed** with the positions we save (the first columns). The last two columns place the *same
boxes* on a flat pitch. They agree with the labels much better, which suggests the labels assume a flat pitch, and are
then up to about 2 m too far from the camera around the middle. Two things support the domed pitch instead:
- The held-out marks above, which do not depend on the labels.
- One label checked by eye. In frame 0, H49's label is on the edge of the centre circle, but in the picture their
  feet are clearly inside it.

This is a likely explanation, not proof. One label is a small check, and even on a flat pitch only 91% are within 2 m.
There is no independent measurement of where the players really stood, so **our true position error is not known**.

The detector itself does not miss people: 99.2% have a match within 4 m. So it was not retrained.

## What was corrected by hand
- **Names.** Automatic ids are H1, H2 and so on. Nine shirt numbers can be read in the video. The other 13 were **taken from
  the labels**, so a video without labels would not have them.
- **The ball.** Wrong detections were removed, some positions were placed by hand, and the frames between them were filled
  with straight lines.

## The ball
Detection alone gives a position in 87% of frames. After the corrections
it has a position in every frame. The labels' ball is only a straight line between events, so the distance to it is not
a measure of accuracy.

## A model for the ball
The pretrained model finds the ball, but also marks many shoes and spare balls. So a second RF-DETR medium was trained
further to find only the ball, on 707 pictures from five other SoccerTrack v2 matches, with the ball marked by eye. It keeps
finds it is at least 50% sure of, and the pretrained model still finds the people.

On 221 pictures from two matches used for neither training nor tuning:

| | Ball found | Wrong finds per picture |
|---|---|---|
| Pretrained model | 78% | 12.9 |
| **Ball model** | **85%** | **0.9** |

On the three clips, before any correction by hand:

| | Clip 1 | Clip 2 | Clip 3 |
|---|---|---|---|
| Frames with a ball, pretrained → ball model | 87% → 95% | 66% → 82% | 86% → 89% |
| Within 2 m of the corrected path | 82% → 87% | 61% → 75% | 91% → 94% |

- **The clips on the page do not use it.** Their ball was found by the pretrained model and corrected by hand.
- **The clips are not a fair test.** Their matches helped choose when to stop training. The corrected path also leans towards
  the pretrained model, which it was built from.
- **It does not help with a ball in the air.** Clip 1's long kick is still placed too far away, in more frames than before,
  because the ball is now seen for longer.
- **It is slower.** The two models together take about 11 seconds per frame, or 2 hours for a 25-second clip.
- **Not tried** at night or on another ground. In one of the two test matches it finds only 75%.

The model's file (127 MB) is not in this repository. With it at `data/models/ball/ball.onnx`, `detect_people.py` uses it.
Without it, the pretrained model finds the ball too. Each clip records which models were used.

## Limits
- **The rules were adjusted while looking at this clip.** Expect worse on another match: see [step 8](08_more_clips.md).
- **A ball in the air is placed as if on the ground**, so it appears too far from the camera until it lands. The one long
  kick was corrected by hand.
- **A few positions still jump** when someone runs in front of a player and hides part of their legs.
- **Marked points are needed** for each camera. The dataset has them; a new video would need them clicked by hand.
- **Goalkeepers** are whoever stands nearest their own goal, and referees wear neither shirt. A defender who stays behind their
  goalkeeper for most of a clip would be mistaken for them.
- **Passes are not detected.** They still come from the dataset.

## Run it
```bash
python scripts/fit_camera.py        # the camera, from the marked points
python scripts/detect_people.py     # 46 minutes, or 2 hours with the ball model; can be stopped and continued
python scripts/build_tracks.py      # tracks and the accuracy table
python scripts/annotate_video.py    # data/tracked/annotated.mp4
```
