#!/usr/bin/env python
"""Run the method on a study described by a settings file (aamos_concordance/dataset_settings/<name>.toml).

    python scripts/run_dataset.py insomnia --check             # read the files and report; no testing
    python scripts/run_dataset.py insomnia --workers 5
    python scripts/run_dataset.py ipredict --world span=union__case=C__null=block
    python scripts/run_dataset.py ipredict --score wide        # sensitivity: two more windows
    python scripts/run_dataset.py ipredict --score mean        # sensitivity: mean instead of median
    python scripts/run_dataset.py ipredict --every-puff        # sensitivity: count puffs, not uses

Files are read from data/<name>/ (AAMOS-00: data/raw/) unless --data-dir is
given. Results go to results/datasets/<name>/: people.csv (one row per person)
and summary.csv, plus comparison.csv (difference in the share concordant)
when a study has a primary group and others; a sensitivity check gets its own subfolder. Both folders are git-ignored because data agreements may not
allow person-level results to be published.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from aamos_concordance import write_sidecar  # noqa: E402
from aamos_concordance.data import sha256_of  # noqa: E402
from aamos_concordance.dataset_run import SCORES, compare_groups, describe, permutations_needed, run_dataset  # noqa: E402
from aamos_concordance.datasets import DatasetError, load_dataset, read_settings  # noqa: E402
from aamos_concordance.worlds import PRIMARY_WORLD, as_world  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", help="settings name, or a path to a .toml file")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--check", action="store_true", help="load and describe the data without running the test")
    parser.add_argument("--world", default=str(PRIMARY_WORLD), help="events datasets: how device events are read")
    parser.add_argument("--score", choices=tuple(SCORES), default="main", help="main, or a sensitivity check: wide (events only), mean")
    parser.add_argument("--every-puff", action="store_true", help="sensitivity: ignore use_gap_seconds and count every device row")
    parser.add_argument("--n-perm", type=int, default=None, help="default: 10,000, or 100 per person if that is more")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        s = read_settings(args.dataset)
        if args.every_puff:
            if s.use_gap_seconds is None:
                raise DatasetError(f"{s.name}: --every-puff is only for studies that set use_gap_seconds")
            s = replace(s, use_gap_seconds=None)
        directory = args.data_dir or REPO_ROOT / "data" / ("raw" if s.name == "aamos00" else s.name)
        ds = load_dataset(s, directory)
    except DatasetError as exc:
        print(f"Cannot use this dataset.\n  {exc}", file=sys.stderr)
        return 2

    per_person = ds.report.groupby("user_key").size()
    print(f"{s.description}\n  {len(ds.people)} people with both records; answers per person: median {per_person.median():.0f}, "
          f"range {per_person.min()}-{per_person.max()}; {int((per_person < 28).sum())} with fewer than 28")
    for g in ds.group_names():
        n = int((ds.people['group'] == g).sum())
        print(f"  group {g}: {n} people, {args.n_perm or permutations_needed(n):,} permutations" + (" (primary)" if g == s.primary_group else ""))
    for note in ds.notes:
        print(f"  note: {note}")
    if args.check:
        return 0

    t0 = time.time()
    result = run_dataset(ds, world=args.world, score=args.score, n_perm=args.n_perm, workers=args.workers)
    world = as_world(args.world).world_id
    out = args.out or REPO_ROOT / "results" / "datasets" / s.name
    if s.kind == "events" and world != str(PRIMARY_WORLD):
        out = out / world
    if args.score != "main":
        out = out / f"score={args.score}"
    if args.every_puff:
        out = out / "every-puff"
    out.mkdir(parents=True, exist_ok=True)
    summary = describe(result)
    config = {"dataset": s.name, "world": world if s.kind == "events" else None, "score": SCORES[args.score].key, "n_perm": args.n_perm, "every_puff": args.every_puff, "notes": ds.notes}
    data = {"data_dir": str(directory), "sha256": {f: sha256_of(directory / f) for f in {s.report.file, s.device.file}}}
    tables = {"people.csv": result, "summary.csv": summary}
    if s.primary_group is not None and len(summary) > 1:
        tables["comparison.csv"] = compare_groups(summary, s.primary_group)
    for name, frame in tables.items():
        frame.to_csv(out / name, index=False)
        write_sidecar(out / name, config=config, data=data, extra={"script": "run_dataset.py"})
    for name, frame in tables.items():
        if name != "people.csv":
            print(f"\n{frame.round(3).to_string(index=False)}")
    print(f"\nWrote {out}/ in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
