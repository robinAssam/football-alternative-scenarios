"""Make the threat grid from StatsBomb open data: python scripts/build_threat.py

Uses every match of the 2015/16 Premier League. Each match is read once and only
its counts are kept, so nothing large is stored.
Terms: https://github.com/statsbomb/open-data
"""

import gzip
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from football_no_options.threat import COLUMNS, GRID_FILE, ROWS, solve

SOURCE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
COMPETITION, SEASON = 2, 27
ZONES = COLUMNS * ROWS
OPEN_PLAY = {None, "Recovery", "Interception"}


def read(path: str):
    request = urllib.request.Request(f"{SOURCE}/{path}", headers={"Accept-Encoding": "gzip"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=60) as reply:
                body = reply.read()
                packed = reply.headers.get("Content-Encoding") == "gzip"
            return json.loads(gzip.decompress(body) if packed else body)
        except OSError:
            if attempt == 2:
                raise


def zone(location) -> int:
    """StatsBomb: 120 x 80, attacking towards x = 120, y pointing down."""
    column = min(int(location[0] / 120 * COLUMNS), COLUMNS - 1)
    row = min(int((80 - location[1]) / 80 * ROWS), ROWS - 1)
    return max(row, 0) * COLUMNS + max(column, 0)


def count(match_id: int):
    """Shots, goals, moves and completed moves of one match, by zone."""
    shots, goals, moves = np.zeros(ZONES), np.zeros(ZONES), np.zeros(ZONES)
    arrivals = np.zeros((ZONES, ZONES))
    for event in read(f"events/{match_id}.json"):
        kind = event["type"]["name"]
        if kind == "Shot" and event["shot"]["type"]["name"] == "Open Play":
            start = zone(event["location"])
            shots[start] += 1
            goals[start] += event["shot"]["outcome"]["name"] == "Goal"
        elif kind in ("Pass", "Carry"):
            detail = event[kind.lower()]
            if detail.get("type", {}).get("name") not in OPEN_PLAY:
                continue
            start = zone(event["location"])
            moves[start] += 1
            if "outcome" not in detail:  # StatsBomb gives an outcome only to failed passes
                arrivals[start, zone(detail["end_location"])] += 1
    return shots, goals, moves, arrivals


def main() -> None:
    matches = [m["match_id"] for m in read(f"matches/{COMPETITION}/{SEASON}.json")]
    total = None
    with ThreadPoolExecutor(12) as pool:
        for counts in pool.map(count, matches):
            total = counts if total is None else [a + b for a, b in zip(total, counts, strict=True)]
    threat = solve(*total).reshape(ROWS, COLUMNS)
    threat = (threat + threat[::-1]) / 2  # left and right are treated alike, which halves the noise
    np.savetxt(GRID_FILE, threat, delimiter=",", fmt="%.5f")
    shots, goals, moves, _ = (int(counts.sum()) for counts in total)
    print(f"{len(matches)} matches, {shots} shots, {goals} goals, {moves} moves")
    print((threat * 100).round(1))


if __name__ == "__main__":
    main()
