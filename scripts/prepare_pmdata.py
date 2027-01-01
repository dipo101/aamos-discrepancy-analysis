#!/usr/bin/env python
"""Download PMData's sleep answers and Fitbit sleep records and line them up by night.

    python scripts/prepare_pmdata.py             # about 8 MB from osf.io/vx4bk into data/pmdata/
    python scripts/run_dataset.py pmdata

Licence: the OSF page says CC BY 4.0 but the licence file inside says CC BY-NC 4.0; follow the stricter one. The data stay
out of git.

Night rules, fixed on 2026-12-29 before any answer was compared with a Fitbit record:

* A night is named by the day the person woke up, as Fitbit does.
* Answers are stamped in UTC and the study was Norwegian, so they are read in Oslo time. An answer given before
  04:00 belongs to the day before: the person had not yet slept that night.
* Entries with every score at 0 are blank forms and are dropped. With two answers for a day, the first is kept.
* Fitbit records repeated under the same id are counted once. The night is the longest main sleep ending that day.
* Hours slept are Fitbit's minutes asleep. Naps included, and time in bed, are kept as sensitivity checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT_LISTING = "https://api.osf.io/v2/nodes/vx4bk/files/osfstorage/"
WANTED = (("pmsys", "wellness.csv"), ("fitbit", "sleep.json"))
SCORES = ["fatigue", "mood", "readiness", "sleep_duration_h", "sleep_quality", "soreness", "stress"]


def _get(url: str) -> bytes:
    for attempt in range(5):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python-client"}), timeout=60).read()
        except OSError:
            if attempt == 4:
                raise
            time.sleep(1 + 2 * attempt)


def _listing(url: str) -> dict:
    found = {}
    while url:
        page = json.loads(_get(url))
        found.update({x["attributes"]["name"]: x for x in page["data"]})
        url = (page.get("links") or {}).get("next")
    return found


def _inside(folder: dict) -> dict:
    return _listing(folder["relationships"]["files"]["links"]["related"]["href"])


def download(out: Path) -> None:
    """Two files per person, each checked against the SHA-256 that OSF lists for it."""
    people = {k: v for k, v in _inside(_listing(ROOT_LISTING)["pmdata"]).items() if v["attributes"]["kind"] == "folder"}

    def person(item):
        folders = _inside(item[1])
        for folder, name in WANTED:
            entry = _inside(folders[folder])[name]
            content = _get(entry["links"]["download"])
            if hashlib.sha256(content).hexdigest() != entry["attributes"]["extra"]["hashes"]["sha256"]:
                raise RuntimeError(f"{item[0]}/{name}: the download does not match OSF's checksum")
            (out / item[0]).mkdir(parents=True, exist_ok=True)
            (out / item[0] / name).write_bytes(content)

    with ThreadPoolExecutor(5) as pool:
        list(pool.map(person, sorted(people.items())))


def report_nights(wellness: pd.DataFrame) -> pd.DataFrame:
    """One answer per day: columns day, hours."""
    w = wellness[(wellness[SCORES] != 0).any(axis=1)]
    local = pd.to_datetime(w["effective_time_frame"], utc=True, format="ISO8601").dt.tz_convert("Europe/Oslo").dt.tz_localize(None)
    out = pd.DataFrame({"at": local, "day": (local - pd.Timedelta(hours=4)).dt.strftime("%Y-%m-%d"), "hours": w["sleep_duration_h"]})
    return out.sort_values("at", kind="stable").drop_duplicates("day")[["day", "hours"]].reset_index(drop=True)


def device_nights(records: list) -> pd.DataFrame:
    """One row per day: main_sleep_hours, main_in_bed_hours, all_sleep_hours."""
    d = pd.DataFrame([{k: r[k] for k in ("logId", "dateOfSleep", "minutesAsleep", "timeInBed", "mainSleep")} for r in records])
    d = d.drop_duplicates("logId")
    main = d[d["mainSleep"]].sort_values("minutesAsleep", ascending=False, kind="stable").drop_duplicates("dateOfSleep").set_index("dateOfSleep")
    out = pd.DataFrame({"main_sleep_hours": main["minutesAsleep"] / 60, "main_in_bed_hours": main["timeInBed"] / 60,
                        "all_sleep_hours": d.groupby("dateOfSleep")["minutesAsleep"].sum() / 60})
    return out.rename_axis("day").sort_index().reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data" / "pmdata")
    args = parser.parse_args()
    original = args.data_dir / "original"
    if not original.exists():
        download(original)
    people = sorted(p for p in original.iterdir() if p.is_dir())
    report = pd.concat([report_nights(pd.read_csv(p / "wellness.csv")).assign(person=p.name) for p in people])
    device = pd.concat([device_nights(json.loads((p / "sleep.json").read_text())).assign(person=p.name) for p in people])
    report.to_csv(args.data_dir / "report.csv", index=False)
    device.to_csv(args.data_dir / "device.csv", index=False)
    print(f"{len(people)} people: {len(report)} answers and {len(device)} Fitbit nights in {args.data_dir}")


if __name__ == "__main__":
    main()
