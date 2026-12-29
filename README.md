# Football No Options

Turn a short football clip into a bird's-eye view, pause it, and ask what would have happened if the pass had gone
somewhere else.

![25 seconds of a match on a 2D pitch](docs/images/clip.gif)

**Status:** One real clip is on the pitch, using the dataset's labels. There is no video tracking, page or
what-if yet. See the [notes](docs/methodology/README.md) for how it works.

## Quick start
Requires Python 3.11+.

```bash
python -m venv .venv                # on Windows, use "py" if "python" is not found
.venv\Scripts\activate              # Windows; macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt     # also installs this project (-e .)
python -m pytest
```

The sample clip is included, so these work straight away:

```bash
python scripts/validate_clip.py data/sample   # check it against the shared format
python scripts/plot_clip.py --frame 441       # draw one moment
```

To build other clips, accept the [dataset's terms](https://huggingface.co/datasets/atomscott/soccertrack-v2), run
`hf auth login`, then see the [clip note](docs/methodology/02_clip_and_labels.md).

Before pushing, run what GitHub runs: `python -m ruff check .`, `python -m ruff format --check .` and
`python -m pytest`.

## Project structure
```
src/football_no_options/   schema (format and validator), dataset (download), truth (labels), plotting
scripts/                   find, build, validate and plot clips
data/sample/               the sample clip
tests/                     pytest
docs/                      how it works, one short note per part, in methodology/
```

## Licence
MIT, see [LICENSE](LICENSE). The sample clip is from SoccerTrack v2, CC BY 4.0: see
[data/sample](data/sample/README.md).
