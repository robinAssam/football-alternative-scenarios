# Football No Options

Turn a short football clip into a bird's-eye view, pause it, and ask what would have happened if the pass had gone
somewhere else.

![The page: match video above a 2D pitch](docs/images/page.jpg)

**Status:** The page plays a real clip above a 2D pitch, using the dataset's labels. There is no what-if or
video tracking of our own yet. See the [notes](docs/methodology/README.md) for how it works.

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

Space plays and pauses, and the arrow keys move one frame. The sample's positions are included but its video is not,
so the pitch plays alone until you cut the video (below).

Other commands:

```bash
python scripts/validate_clip.py data/sample   # check it against the shared format
python scripts/plot_clip.py --frame 441       # draw one moment
```

To cut the sample's video or build other clips, accept the [dataset's terms](https://huggingface.co/datasets/atomscott/soccertrack-v2), run
`hf auth login`, run `python scripts/build_clip.py --video`, and see the [clip note](docs/methodology/02_clip_and_labels.md).

Before pushing, run what GitHub runs: `python -m ruff check .`, `python -m ruff format --check .` and
`python -m pytest`; for the page, `npm run check`, `npm test` and `npm run build` in `web/`. To work on the page, run
`npm run dev` there next to the API.

## Project structure
```
src/football_no_options/   schema (format and validator), dataset (download), truth (labels), plotting, api
web/                       the page (React, TypeScript)
scripts/                   find, build, validate and plot clips
data/sample/               the sample clip
tests/                     pytest
docs/                      how it works, one short note per part, in methodology/
```

## Licence
MIT, see [LICENSE](LICENSE). The sample clip is from SoccerTrack v2, CC BY 4.0: see
[data/sample](data/sample/README.md).
