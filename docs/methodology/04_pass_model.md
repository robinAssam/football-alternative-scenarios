# 4. Pass model

How likely is a pass to reach a teammate? Code: [`pass_model.py`](../../src/football_no_options/pass_model.py).
It gives the **chance** only. What a pass is worth (its threat) comes with the what-if in step 5.

## Result
Tuned on Metrica's sample Game 1 and fixed before Games 2 and 3 were scored. Lower is better.

| Brier score | Game 2 | Game 3 |
|---|---|---|
| Always giving Game 1's average (87%) | 0.0909 | 0.0755 |
| Pitch control alone | 0.0705 | 0.0735 |
| **Pass model** | **0.0676** | **0.0638** |

The target, beating the average, is met on both. The gain over pitch control alone is clear on Game 3, but on Game 2 it
is small enough to be chance (95% range −0.001 to 0.007).

![Chance given by the model against passes that arrived](../images/calibration.png)

Each dot is a sixth of the match's passes, with its 95% range. Dots on the line are perfect. Likely passes are close to
it. **Risky passes arrive more often than the model says**: it gave the riskiest group 52% and 58%, and 64% and 72%
arrived.

## How it works
1. **Target:** the passing team's pitch control where the ball would meet the receiver, from
   [spearman-pitch-control](https://github.com/robinAssam/spearman-pitch-control). The passer is left out.
2. **Lane:** how close the ball comes to each defender on its way, if they keep their current velocity. A defender on
   the line counts fully, one 2 m away about 60%, one 4 m away about 14%. The first 2 m and last 3 m are left out: a
   defender by the passer is quickly passed, and one by the receiver is already counted by pitch control.
3. **Together:** a logistic formula with three fitted weights. One defender on the line cuts the odds to a third.

The lane width was chosen by ten-fold cross-validation inside Game 1. Leaving out the ends, and the formula itself, were
also chosen by comparing options on Game 1.

## A simpler formula that did not work
The first version multiplied pitch control by `exp(−λ × time defenders are near the ball)`, and expected tuning to raise λ above
4.3. On Game 1 the best λ was about **0.3**, which hardly uses the lane at all: the ball passes a defender in
hundredths of a second, so time near the ball says little.

It also assumed that a defender on the line should stop most passes. Real passes disagree:

| Nearest defender to the line, Game 1 | Passes | Arrived |
|---|---|---|
| Under 0.5 m | 36 | 42% |
| 0.5–1 m | 42 | 60% |
| 1–2 m | 90 | 71% |
| 2–3 m | 89 | 83% |
| 3–5 m | 151 | 88% |
| Over 5 m | 342 | 96% |

## Who was a failed pass meant for?
The data records only where a failed pass was cut out. Using that point would give the answer away, since a defender is
standing there. So every pass, completed or not, is aimed at the teammate closest to its direction. For completed
passes, where the answer is known, this finds the real receiver 93% of the time in Game 1, 94% in Game 2 and 85% in
Game 3.

## Limits
- **A blocked lane is judged too kindly when the receiver is free.** On Games 2 and 3 the model gave these passes 94%, and
  89% arrived (55 of 62). In a made-up case with one defender exactly on the line, it says 95%.
- **There is no ball height.** Those passes often succeed because they are lifted or bent. The model cannot tell a
  lifted pass from one along the ground, so `lane_gap` and `lane_threat` say who is in the way. The page must show them.
- **Only passes that players chose are scored.** They avoid hopeless ones, so the chance of a pass nobody would try is
  less certain, and this test cannot prove a what-if right.
- **Left out:** headers, crosses, clearances, goal kicks, deep balls, passes under 3 m, and moments without a tracked ball.
- **Three matches from one provider.** Passes in a match are related, so the ranges are somewhat too narrow.

## Run it
```bash
python scripts/download_metrica.py      # about 175 MB, once
python scripts/tune_pass_model.py       # Game 1
python scripts/evaluate_pass_model.py   # Games 2 and 3, and the chart
```
