"""Download Metrica Sports' public sample matches: python scripts/download_metrica.py

About 175 MB into data/raw/metrica/. They are used only to tune and test the
pass model. Source and terms: https://github.com/metrica-sports/sample-data
"""

import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SOURCE = "https://raw.githubusercontent.com/metrica-sports/sample-data/master/data"
FOLDER = Path("data/raw/metrica")
CSV_FILES = ["RawEventsData.csv", "RawTrackingData_Home_Team.csv", "RawTrackingData_Away_Team.csv"]
FILES = {
    1: CSV_FILES,
    2: CSV_FILES,
    3: ["events.json", "metadata.xml", "tracking.txt"],
}


def fetch(name: str) -> None:
    target = FOLDER / name
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".part")  # so an interrupted download is not taken for a full file
    urllib.request.urlretrieve(f"{SOURCE}/{name}", part)
    part.replace(target)
    print(target)


if __name__ == "__main__":
    names = [f"Sample_Game_{g}/Sample_Game_{g}_{file}" for g, files in FILES.items() for file in files]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, names))
