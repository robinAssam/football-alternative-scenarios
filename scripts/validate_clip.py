"""Check a clip folder against the shared format: python scripts/validate_clip.py <folder>"""

import argparse
import sys

from football_no_options.schema import FormatError, load_clip, validate


def main() -> int:
    parser = argparse.ArgumentParser(description="Check a clip folder against the shared format.")
    parser.add_argument("folder", help="folder with clip.json, tracking.csv and events.csv")
    folder = parser.parse_args().folder
    try:
        problems = validate(load_clip(folder))
    except FormatError as error:
        problems = [str(error)]
    for problem in problems:
        print(problem)
    print(f"{folder}: {'valid' if not problems else f'{len(problems)} problem(s)'}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
