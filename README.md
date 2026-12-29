# Football No Options

Turn a short football clip into a bird's-eye view, pause it, and ask what would have happened if the pass had gone
somewhere else.

**Status:** The shared match format, its validator and the automatic checks exist. There is no video
tracking, page or what-if yet.

## Quick start
Requires Python 3.11+.

```bash
python -m venv .venv                # on Windows, use "py" if "python" is not found
.venv\Scripts\activate              # Windows; macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt     # also installs this project (-e .)
python -m pytest
```

Check a clip folder:

```bash
python scripts/validate_clip.py path/to/clip
```

Before pushing, run what GitHub runs: `python -m ruff check .`, `python -m ruff format --check .` and
`python -m pytest`.

## Project structure
```
src/football_no_options/   schema.py: shared format and validator
scripts/                   validate_clip.py
tests/                     pytest, using invented data
docs/                      how it works, one short note per part, in methodology/
```

## Licence
MIT, see [LICENSE](LICENSE). Match data is not included and keeps its own licence.
