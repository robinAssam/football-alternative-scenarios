# 6. Video to positions

Find everyone in the sample's video, follow them, split the teams, and place them on the pitch in metres.

![Our tracking on the video, a close-up around the ball, and the same moment on the pitch](../images/tracking.jpg)

Code: [`vision/`](../../src/football_no_options/vision). Everything here runs on the laptop, without a graphics card: the
detector runs through ONNX Runtime. Windows Smart App Control blocks PyTorch, and stays on.

## The steps
1. **Find people and the ball.** RF-DETR medium, as trained on everyday photos (COCO), on eight overlapping tiles per
   frame. About 4.5 seconds per frame: 46 minutes for the 25-second clip.
2. **Follow them.** ByteTrack. BoT-SORT gave the same positions but 4 id swaps instead of 2.
3. **Teams.** The middle shirt colour over a whole track, grouped by likeness. The two most common shirts are the teams.
   A track is cut where two people swap shirts, because then the tracker has mixed them up.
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
Compared with the dataset's labels, on all 625 frames. "Before" is fully automatic.

| | Target | Before | After | Before, flat pitch | After, flat pitch |
|---|---|---|---|---|---|
| Players within 2 m of their label | 95% | **61.5%** | 61.4% | 91.2% | 91.2% |
| Players within 4 m | | 99.2% | 99.2% | 99.9% | 99.9% |
| Median distance | 1.0 m | **1.61 m** | 1.61 m | 0.83 m | 0.83 m |
| 95% within | 2.5 m | **3.23 m** | 3.23 m | 2.37 m | 2.36 m |
| Id swaps | 0 after | 2 | 0 | 2 | 0 |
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
- **One mix-up.** A8 runs in front of H7 and their tracks break into pieces. The frames were found with the labels.
- **The ball.** Six detections that were a mark on the grass, a boot or a shirt number were removed. Thirteen positions were
  placed by hand, and the frames between them filled with straight lines.

## The ball
Detection alone gives a position in 93% of frames. Of 28 random ones checked by eye, 27 were the ball. After the corrections
it has a position in every frame. The labels' ball is only a straight line between events, so the distance to it is not
a measure of accuracy.

## Limits
- **One clip, and the rules were adjusted while looking at it.** Shirt limits, the swap rule and the ball rules were changed
  until this clip came out right. Expect worse on another match.
- **A ball in the air is placed as if on the ground**, so it appears too far from the camera until it lands. The one long
  kick was corrected by hand.
- **A few positions still jump** when someone runs in front of a player and hides part of their legs.
- **Marked points are needed** for each camera. The dataset has them; a new video would need them clicked by hand.
- **Goalkeepers and referees** are found by standing furthest left or right, and by wearing neither shirt. A
  goalkeeper dressed like either team would be missed.
- **Passes are not detected.** They still come from the dataset.

## Run it
```bash
python scripts/fit_camera.py        # the camera, from the marked points
python scripts/detect_people.py     # about 46 minutes; can be stopped and continued
python scripts/build_tracks.py      # tracks and the accuracy table
python scripts/annotate_video.py    # data/tracked/annotated.mp4
```
