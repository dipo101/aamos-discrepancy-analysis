#!/usr/bin/env python
"""Items 16-18: the sensitivity grid over every built world, its marginals, and the rerun list.

Writes to results/v2/sensitivity/:
  grid.csv                 world x spec x threshold: concordant set, size, changed vs baseline, joiners, leavers
  world_stability.csv      item 16 marginal: the set per world at the primary spec and threshold
                           (case B collapsed to "patient:k/n" per span)
  case_b_stability.csv     item 17: per span x patient, counts over imputations of significant /
                           above threshold / concordant
  spec_stability.csv       one-at-a-time analytical sensitivities vs the primary spec, per world
  null_schemes.csv         block-permutation p-values next to the shuffle ones (worlds built with --null-schemes)
  threshold_curve.csv      item 16 marginal: set size vs threshold for the baseline, per spec
  worlds_to_rerun.json     item 18: worlds whose primary set differs from the baseline (exact set equality)

Usage:  python scripts/sensitivity_grid.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from aamos_concordance import write_sidecar  # noqa: E402
from aamos_concordance.sensitivity import (  # noqa: E402
    ONE_AT_A_TIME_SPECS, PREVIOUS_ONE_AT_A_TIME_SPECS, case_b_stability, grid, grid_baseline, load_world_summaries, null_scheme_comparison, spec_stability, threshold_curve, world_stability, worlds_to_rerun,
)
from aamos_concordance.summary import PREVIOUS_PRIMARY, PRIMARY  # noqa: E402
from aamos_concordance.null_schemes import DEFAULT_NULL_SCHEME, PRIMARY_NULL_SCHEME  # noqa: E402
from aamos_concordance.worlds import V2_DIR  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shuffle", action="store_true",
                        help="the comparison grid under v1's plain shuffle, written to sensitivity/shuffle/")
    args = parser.parse_args(argv)
    out = V2_DIR / "sensitivity" / "shuffle" if args.shuffle else V2_DIR / "sensitivity"
    out.mkdir(parents=True, exist_ok=True)
    summaries = load_world_summaries(null_scheme=DEFAULT_NULL_SCHEME if args.shuffle else PRIMARY_NULL_SCHEME)
    baseline = grid_baseline(summaries)
    spec = PREVIOUS_PRIMARY if args.shuffle else PRIMARY  # the shuffle grid is archived as it was reported
    extra = {"script": "sensitivity_grid.py", "worlds": sorted(summaries), "primary_spec": spec.key, "baseline": baseline}

    as_archived = (lambda t: t.drop(columns="perfect")) if args.shuffle else (lambda t: t)  # option newer than the archive
    g = as_archived(grid(summaries))
    g.to_csv(out / "grid.csv", index=False)
    write_sidecar(out / "grid.csv", extra=extra)

    ws = world_stability(summaries, spec=spec)
    ws.to_csv(out / "world_stability.csv", index=False)
    write_sidecar(out / "world_stability.csv", extra=extra)

    cb = case_b_stability(summaries, spec=spec)
    cb.to_csv(out / "case_b_stability.csv", index=False)
    write_sidecar(out / "case_b_stability.csv", extra=extra)

    ss = spec_stability(summaries, specs=PREVIOUS_ONE_AT_A_TIME_SPECS if args.shuffle else ONE_AT_A_TIME_SPECS)
    ss.to_csv(out / "spec_stability.csv", index=False)
    write_sidecar(out / "spec_stability.csv", extra=extra)

    ns = null_scheme_comparison() if not args.shuffle else pd.DataFrame()
    if not ns.empty:
        ns.to_csv(out / "null_schemes.csv", index=False)
        write_sidecar(out / "null_schemes.csv", extra=extra)

    tc = as_archived(threshold_curve(summaries[baseline]))
    tc.to_csv(out / "threshold_curve.csv", index=False)
    write_sidecar(out / "threshold_curve.csv", extra=extra)

    rerun = worlds_to_rerun(summaries, spec=spec)
    (out / "worlds_to_rerun.json").write_text(json.dumps({"baseline": baseline, "spec": spec.key,
                                                            "threshold": 0.5, **rerun}, indent=2) + "\n")

    print(f"{len(summaries)} worlds, {len(g)} grid cells\n")
    print(f"World stability at the primary spec ({spec}, t = 0.5):")
    print(ws[["world_id", "n_concordant", "concordant", "changed", "joiners", "leavers", "imputations"]].to_string(index=False))
    print("\nOne-at-a-time sensitivities vs the primary spec (baseline world):")
    base = ss[ss.world_id == baseline]
    print(base[["spec", "n_assessed", "n_concordant", "concordant", "joiners", "leavers"]].to_string(index=False))
    print("\nCase B stability (patients concordant in at least one imputation):")
    print(cb[cb.n_concordant > 0][["span", "duplicates", "patient_id", "n_imputations", "n_significant", "n_above_threshold", "n_concordant", "mean_observed_z"]].round(3).to_string(index=False))
    print(f"\nScope guard: rerun downstream for {rerun['rerun']}; "
          f"differ but empty: {rerun['empty']}; case B families flagged: {rerun['case_b_flagged']}")
    print(f"\nWrote {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
