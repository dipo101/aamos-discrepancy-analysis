#!/usr/bin/env python
"""Run the two planned checks on a study. Run scripts/run_dataset.py first: these sit beside its result.

    python scripts/check_dataset.py aamos00 mismatched --workers 6   # is the method fooled by other people's devices?
    python scripts/check_dataset.py aamos00 trend --workers 6        # does the score survive without slow trends?

What each check does is described in aamos_concordance/checks.py. Results go to results/datasets/<name>/check=<check>/,
which is git-ignored.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from aamos_concordance import write_sidecar  # noqa: E402
from aamos_concordance.checks import MAX_ROUNDS, TREND_WINDOW, describe_mismatched, mismatched_check, trend_check  # noqa: E402
from aamos_concordance.data import sha256_of  # noqa: E402
from aamos_concordance.datasets import DatasetError, load_dataset, read_settings  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", help="settings name, or a path to a .toml file")
    parser.add_argument("check", choices=("mismatched", "trend"))
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--n-perm", type=int, default=None, help="default: 10,000, or 100 per person if that is more")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        s = read_settings(args.dataset)
        directory = args.data_dir or REPO_ROOT / "data" / ("raw" if s.name == "aamos00" else s.name)
        ds = load_dataset(s, directory)
    except DatasetError as exc:
        print(f"Cannot use this dataset.\n  {exc}", file=sys.stderr)
        return 2
    t0 = time.time()
    if args.check == "mismatched":
        result, name = mismatched_check(ds, n_perm=args.n_perm, workers=args.workers), "pairs.csv"
        shown = describe_mismatched(result)
    else:
        result, name = trend_check(ds, n_perm=args.n_perm, workers=args.workers), "people.csv"
        shown = result.drop(columns="user_key")
    out = args.out or REPO_ROOT / "results" / "datasets" / s.name / f"check={args.check}"
    out.mkdir(parents=True, exist_ok=True)
    result.to_csv(out / name, index=False)
    write_sidecar(out / name, config={"dataset": s.name, "check": args.check, "n_perm": args.n_perm, "max_rounds": MAX_ROUNDS,
                                      "trend_window": TREND_WINDOW, "notes": ds.notes},
                  data={"data_dir": str(directory), "sha256": {f: sha256_of(directory / f) for f in {s.report.file, s.device.file}}},
                  extra={"script": "check_dataset.py"})
    print(f"{shown.round(4).to_string(index=False)}\n\nWrote {out}/ in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
