# Football Alternative Scenarios

Turn a short football clip into a live tactics-board pause it, and ask what would have happened if the ball had gone
somewhere else.

**[Try it live](https://football-alternative-scenarios.onrender.com)**. It runs on a free server that sleeps when nobody
uses it, so the first visit can take about a minute to load. Runs smoother locally.

![The page: the match video, a 2D pitch, and the safest suggested pass compared with the real one](docs/images/our_tracking.jpg)

**Status:** **Work in progress** The tracking needs some corrections, passes still come from dataset and it has only been tried on three clips from the same ground.
See the [notes](docs/methodology/README.md)
for how it works.

## Features
- **Video and tactics board together.** The match video and a bird's-eye view of the pitch show the same moment, on three
  clips.
- **Try a different pass.** Pause when a player has the ball and click a teammate or a spot. The page compares your pass with
  the real one.
- **Step through suggested passes.** Every clearly safer pass is listed, with the safest and the highest value one labelled.
  Click one, or use the arrows, to see it on the tactics board.
- **Correct several players' positions.** Pause and drag as many players as you like, as a coach would when going through a
  clip. Dashed lines show where they came from. Undo one move at a time, or reset them all.
- **See who controls the pitch.** Switch on pitch control above the pitch or in the menu: blue areas favour Home and orange ones Away. It is redrawn
  every time you move a player.

![Dragging three blue players: the pitch control changes, and the pass to #6 becomes much riskier](docs/images/move_players.gif)

In this example, #8 could have made a safe pass to #6. After three blue players are moved, the safety of that pass drops from 81
to 10 out of 99. These are a model's estimates, not proof of what would have happened.

## Quick start
Requires Python 3.11+, and Node.js 22.12+ to build the page.

```bash
python -m venv .venv                # on Windows, use "py" if "python" is not found
.venv\Scripts\activate              # Windows; macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt     # also installs this project (-e .)
python -m pytest
```

Build the page once, then start it and open <http://127.0.0.1:8000>:

```bash
npm --prefix web ci
npm --prefix web run build
python -m uvicorn football_no_options.api:app
```

Space plays and pauses, and the arrow keys move one frame. The positions and small copies of the videos
of three clips are included.

Other commands:

```bash
python scripts/validate_clip.py data/sample   # check it against the shared format
python scripts/plot_clip.py --frame 441       # draw one moment
```

To cut the full-size video or build other clips, accept the [dataset's terms](https://huggingface.co/datasets/atomscott/soccertrack-v2), run
`hf auth login`, run `python scripts/build_clip.py --video`, and see the [clip note](docs/methodology/02_clip_and_labels.md).

To track the video yourself, follow the [tracking note](docs/methodology/06_tracking.md#run-it). To cut a
video from another camera into usable shots, see [videos from other cameras](docs/methodology/09_any_video.md),
and then [find the pitch in them](docs/methodology/10_moving_camera.md).

Before pushing, run what GitHub runs: `python -m ruff check .`, `python -m ruff format --check .` and
`python -m pytest`; for the page, `npm run check`, `npm test` and `npm run build` in `web/`. To work on the page, run
`npm run dev` there next to the API.

## Hosting
The [`Dockerfile`](Dockerfile) puts the page and its API in one image, and [`render.yaml`](render.yaml) tells
[Render](https://render.com) how to run it. GitHub builds and tests that image, with the free plan's memory limit, on every
pull request.

## Project structure
```
src/football_no_options/   schema (format and validator), dataset (download), truth (labels), plotting, api,
                           pass_model, metrica (its test data), scoring, threat, what_if
  vision/                  video to positions: shots, camera, detect, follow, teams, clean, score
web/                       the page (React, TypeScript)
scripts/                   find, build, validate and plot clips; tune and test the pass model; track the video
data/sample/               the sample clip, with the dataset's positions
data/tracked/              the same clip, with our own tracking and corrections by hand
data/clips/                two more clips, each with both kinds of positions
tests/                     pytest
docs/                      how it works, one short note per part, in methodology/
```

## Licence
MIT, see [LICENSE](LICENSE). The clips and their videos are from SoccerTrack v2, CC BY 4.0: see
[data/sample](data/sample/README.md) and [data/clips](data/clips/README.md). The detector is
[RF-DETR medium](https://huggingface.co/onnx-community/rfdetr_medium-ONNX) (Apache 2.0), downloaded when first used. The optional
[ball model](docs/methodology/06_tracking.md#a-model-for-the-ball) is the same model trained further on SoccerTrack v2 pictures. The models that find
the pitch are [PnLCalib's](docs/methodology/10_moving_camera.md#run-it) (CC BY 4.0), not included. The pass model is tuned and tested on
[Metrica Sports' sample data](https://github.com/metrica-sports/sample-data), which is not included. The threat grid is
calculated from [StatsBomb open data](https://github.com/statsbomb/open-data). StatsBomb's logo belongs to StatsBomb.
