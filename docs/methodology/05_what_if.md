# 5. What-if

Pause when a player has the ball, choose another pass, and compare it with the one that was really played.

![#8 passes to #50 instead of #18](../images/what_if.jpg)

Code: [`what_if.py`](../../src/football_no_options/what_if.py), [`threat.py`](../../src/football_no_options/threat.py) and
[`WhatIfPanel.tsx`](../../web/src/WhatIfPanel.tsx). This note was written with the dataset's labels as
positions. The page now uses our own tracking, with a wider range: see [step 7](07_our_tracking.md).

## Using it
- **Click a teammate** to pass where the ball would meet them, or **click a spot** to pass there.
- **Drag other players** first, as many as you like, to ask "what if they had stood here?". This works in any paused
  frame, also when nobody has the ball. The player on the ball stays where they are.
- With the keyboard, Tab moves between teammates and Enter passes to one.

## What the numbers mean
| Row | Meaning |
|---|---|
| Arrives | The [pass model's](04_pass_model.md) chance, with a range |
| Safety | 1 to 99: the percentage of real passes that were no more likely to arrive |
| Worth | `chance × own threat there − (1 − chance) × opponent's threat there`, in goals per 100 such passes |

**Threat** is how likely a team is to score soon with the ball in a part of the pitch
([expected threat](https://karun.in/blog/expected-threat.html)). The 16 × 12 grid is counted from all 380 matches of the
2015/16 Premier League in StatsBomb's open data, open play only. It runs from about 0.2% by a team's own corner flag to
25% in front of the opponent's goal.

**The range** comes from repeating the calculation 50 times with every position and speed shifted by a typical error, and
keeping the middle 80%. It covers those errors only. It does not cover the model being wrong.

## Safety
Most passes arrive, so chances bunch together: 93% and 99% look alike, but the first is lost seven times as often. The
safety score compares a pass with the 3,016 usable passes in Metrica's three sample matches. 50 is a typical pass. In
those matches:

| Safety | Passes that arrived |
|---|---|
| Under 20 | 65% |
| 20–40 | 90% |
| 40–60 | 96% |
| 60–80 | 99% |
| 80 and over | 99% |

So above 60 a higher score hardly matters. Code: [`safety.py`](../../src/football_no_options/safety.py).

**The suggested passes** are all passes to a teammate that gain at least 10 points of safety on the real one. The one with the
highest safety is labelled *Safest*, and the one worth the most *Highest value*; they are often different. Offside teammates
are left out, and so are passes with a defender within 1 m of the line, because the model is too kind to those. Choosing one
shows it on the pitch at the moment the real pass was played.

At 17.6 s, #8's lost pass to #18 scores 41 and is worth +0.9. A pass to #6 scores 81 and is worth +0.6.

The real and suggested passes are always scored at the moment the real one was played. A pass you try is scored at the moment
you paused, and the page says so when the two differ.

Safety says how likely the ball is to be kept, not where it would be lost. That is part of Worth.

## Pitch control on the pitch
A switch above the pitch, also in the side menu, colours the pitch by who would probably win the ball if it were played there now: blue for Home,
orange for Away, plain grass where it is even. It is off at first, shows only while paused, and is redrawn when you move a
player.

It is the same [pitch control model](https://github.com/robinAssam/spearman-pitch-control) (Spearman, 2018) that scores the
end of a pass, worked out for 50 × 32 cells. Three differences and limits matter when reading it:
- **It is not the chance of a pass.** It ignores defenders on the way there, which the pass scores include.
- **Attackers who are offside count for nothing**, as they may not receive the ball. The page marks
  them, because moving someone past the last defender would otherwise seem to do nothing.
- **It has no range.** Edges between the colours can move with small errors in the positions.

The team on the ball comes from the pass list. Without a ball position there is no map, and the page says so. One takes
20 to 35 ms on the laptop.

## Fair comparison
The real pass is scored by the same model at the moment it was played, and the model is not told its result. A lost pass
is recorded only up to where it was cut out, so it is aimed at the teammate it was most likely meant for. The page warns
when a defender is within 1 m of either pass's line, because the model is too kind to those.

## Speeds from rounded positions
The labels jump in steps of 1.05 × 0.68 m, so speeds cannot be read off directly. To choose the smoothing, Metrica
Game 1's finer positions were rounded in the same way and compared with their true speeds:

| Window | Speed error | Position error |
|---|---|---|
| 0.3 s (used for Metrica) | 1.46 m/s | 0.23 m |
| 1 s | 0.36 m/s | 0.17 m |
| **2 s (chosen)** | **0.19 m/s** | **0.14 m** |
| 2.5 s | 0.19 m/s | 0.13 m |

The range uses 0.2 m/s and 0.15 m. The labels may have other errors that this does not show, so the real range is wider.

## Checks
- An answer takes about 0.2 seconds on the laptop, with the 50 repeats. The target was under 1 second.
- The real and suggested passes of the three clips never change, so they are scored once by `scripts/score_passes.py` and saved
  in `passes.json`. The free server took 5 seconds or more for each of them. A test checks that they are up to date.
- In headless Edge: clicking a teammate and a spot, dragging, clearing, the keyboard, and a narrow window all worked,
  with no errors. The video and pitch still showed the same frame.

## Limits
- **It is an estimate, not a prediction** of what would have happened. Nothing here can prove an alternative right.
- **Threat looks only at where the ball is.** It does not know how many defenders are in front of the receiver.
- **A Premier League grid** is used for a university match.
- **A moved player keeps their speed**, and nobody else reacts to the move. The real and suggested passes keep the original
  positions.
- **Who has the ball** comes from the pass list. While the ball is on its way, no question can be asked.

## Run it
```bash
python scripts/build_threat.py       # remakes the threat grid from StatsBomb (about a minute)
python scripts/build_safety.py       # remakes the safety table; needs the Metrica data
python scripts/score_passes.py       # scores the clips' real passes again, after a change to a clip or the model
python scripts/tune_smoothing.py     # the smoothing table; needs the Metrica data
```
