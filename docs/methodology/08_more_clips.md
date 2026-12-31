# 8. Two more clips, and fewer mix-ups

The tracking was built while looking at one clip. This step tries it on two more, fixes what went wrong, and puts all
three on the page.

## The clips
All 25 seconds long, from [SoccerTrack v2](https://huggingface.co/datasets/atomscott/soccertrack-v2).

| Clip | Match | Part | Used for |
|---|---|---|---|
| 1 | `117093` | first half, frames 23976–24600 | building the tracking |
| 2 | `128057` | first half, frames 15226–15850 | finding what goes wrong, and fixing it |
| 3 | `132877` | first half, frames 11826–12450 | one test on a clip that the rules had not seen |

The first choice for clip 3, match `132831`, was rejected: its labels put three completed passes 19 to 26 m from the
receiver. The rule then became the next match with consistent labels and marked pitch points that fit within 0.5 m. It was
set before seeing any tracking results from the match.

## What was wrong, and what changed
**Players swapped identities.** A tracker goes by position, so when two players overlap it can come out following the wrong
one. Now every track is cut where its player overlaps someone, and the clean pieces are joined again for everyone at once.
Movement, shirt colour and the tracker's own opinion all count.
Code: [`crossings.py`](../../src/football_no_options/vision/crossings.py).

**Other things were taken for the ball**: penalty spots, a linesman's flag, and weak sightings that added up over time.
The first two are now left out, and weak sightings count for less. The cost is more moments without a ball.

## Results
Fully automatic, before any correction by hand. Scored on a flat pitch, which matches the labels better
([why](06_tracking.md#the-pitch-is-not-flat)).

| | Clip 1 before → now | Clip 2 before → now | **Clip 3, unseen**: before → after |
|---|---|---|---|
| Identity swaps | 2 → 0 | 21 → 6 | **6 → 4** |
| Time on the right team | 99.9% → 99.99% | 94.7% → 99.4% | **95.5% → 96.1%** |
| Frames with a ball position | 92.6% → 86.7% | 76.5% → 66.4% | **88.5% → 85.9%** |
| Ball over 10 m from the label | 6 → 3 frames | 91 → 5 frames | **7 → 1 frames** |
| Players within 2 m of their label | 91.2% → 91.1% | 96.2% → 95.8% | **98.2% → 98.1%** |

**Clip 3 is the fair test, and the gain there was small.** The large gains on clips 1 and 2 are on clips that the rules were
adjusted on.

Two mistakes on clip 3 were then fixed, so it is no longer unseen:
- After a long overlap, the tracker's opinion outweighed the shirt colour. It now counts for nothing after a second.
- The referee, near the middle, was taken for the goalkeeper, whose pink shirt was grouped with the white team's. The
  goalkeeper is now whoever stands nearest their own goal.

With those fixes clip 3 has 0 swaps and is on the right team 99.99% of the time, and clips 1 and 2 did not get worse. **That is not
a test result.** A new clip should be expected to do about as well as 6 → 4, not as well as 0.

In clip 2, two of the six swaps are only the scoring confusing the referee with a player beside them.

## Corrected by hand
In [`data/corrections`](../../data/corrections), one file per clip. Mistakes were found with the help of the labels, then
checked in the video.

| | Clip 1 | Clip 2 | Clip 3 |
|---|---|---|---|
| Identities put right | 0 | 3 changes | 0 |
| Shirt numbers | all 22 matched to the labels | same | same |
| Frames with a ball position, after | 100% | 95.0% | 94.2% |

After this no player is ever more than 6 m from their own label.

## Does it change the answers?
The chance of each real pass, from our tracking and from the labels, differs by at most 9 points over the 30 passes, and by
3 or less for 23 of them. One pass in clip 3 (#6 to #91) has a range of 6–82%: small shifts in position decide the answer
there, so it says little.

## Limits
- **Three clips, one ground, one camera position, blue against white.** Nothing here shows how it does elsewhere.
- **Players in the same shirt can still swap** when they challenge for the ball together. Shirt colour cannot help.
- **The ball is still the weakest part.** It is lost when hidden or in the air. A [separate ball
  model](06_tracking.md#a-model-for-the-ball) finds it more often, but these clips do not use it. Gaps over half a second are left empty, because
  guesses there were mostly wrong. The one lofted pass that left a gap, in clip 2, was put right by hand: straight lines from
  the kick to the bounce, and on to where it landed.
- **The domed pitch is less certain than step 6 suggests.** On clip 2 the marked points fit a flat pitch better at the median
  (0.38 m against 0.44 m), though not at the 90% mark (1.37 m against 1.12 m). On clip 3 the two are about equal.
- **Passes and most shirt numbers come from the dataset.**

## Run it
```bash
python scripts/build_clip.py --match 132877 --half 1 --first 11826 --last 12450 --output data/clips/132877 --video
python scripts/fit_camera.py --match 132877
python scripts/detect_people.py --clip data/clips/132877      # 40 to 60 minutes on a laptop
python scripts/build_tracks.py --clip data/clips/132877 --output data/clips/132877/tracked
```
