"""Two checks reported beside the main result of any dataset. Neither changes who is called concordant.

* :func:`mismatched_check` sets each person's answers against *other people's* devices. Those pairs should not agree, so
  the share called concordant shows how often the method is fooled on this dataset.
* :func:`trend_check` asks whether a person's score survives once slow change is taken out. Two records that both start
  high and then settle agree overall even if no single day matches.

The trend check repeats the main score and test after subtracting, in every analysis, each record's own running mean over
:data:`TREND_WINDOW` answers. A sudden change, such as a new treatment, is only partly removed: the running mean smooths it over about four weeks.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from . import definitions, engine
from .batch import keep_perfect
from .dataset_run import CONCORDANT, NOT_ASSESSABLE, _events_tables, _paired_tables, permutations_needed, run_dataset
from .datasets import REPORT_VALUE, Dataset
from .null_schemes import block_length_for, block_permutations
from .summary import ALPHA, PRIMARY, permutation_p_values
from .worlds import PRIMARY_WORLD, as_world

TREND_WINDOW = 29      # answers, centred: two weeks either side
MAX_ROUNDS = 15        # each person meets at most this many others


# --------------------------------------------------------------------------
# Mismatched people
# --------------------------------------------------------------------------

def mismatch(dataset: Dataset, step: int) -> Dataset:
    """Give everyone the device of the person ``step`` places on in their group.

    The two are lined up on their first answers and cut to the shorter record. ``people`` gains ``device_from``.
    """
    report, device, people = [], [], []
    for _, g in dataset.people.groupby("group", sort=False):
        keys = g["user_key"].tolist()
        for i, a in enumerate(keys):
            b = keys[(i + step) % len(keys)]
            if a == b:
                continue
            mine, theirs = (dataset.report[dataset.report.user_key == k] for k in (a, b))
            shift = int(mine.date.min() - theirs.date.min())
            end = min(mine.date.max(), theirs.date.max() + shift)
            d = dataset.device[dataset.device.user_key == b]
            d = d.assign(user_key=a, date=d.date + shift)
            report.append(mine[mine.date <= end])
            device.append(d[d.date <= end])
            people.append(g[g.user_key == a].assign(device_from=g.person[g.user_key == b].item()))
    if not people:
        raise ValueError("mismatching needs a group of at least two people")
    return replace(dataset, report=pd.concat(report, ignore_index=True), device=pd.concat(device, ignore_index=True),
                   people=pd.concat(people, ignore_index=True))


def _mismatched_round(job: Tuple) -> pd.DataFrame:
    dataset, step, n_perm = job
    pairs = mismatch(dataset, step)
    r = run_dataset(pairs, n_perm=n_perm, groups=[g for g in dataset.group_names() if g in set(pairs.people["group"])])
    return r.merge(pairs.people[["user_key", "device_from"]], on="user_key").assign(step=step)


def mismatched_check(dataset: Dataset, *, n_perm: int | None = None, rounds: int = MAX_ROUNDS, workers: int = 1) -> pd.DataFrame:
    """One row per mismatched pair, judged exactly as a real pair is."""
    largest = int(dataset.people.groupby("group").size().max())
    # in a small group, steps beyond its size would repeat pairs
    jobs = [(dataset, k, n_perm) for k in range(1, min(rounds, largest - 1) + 1)]
    r = pd.concat(_map(_mismatched_round, jobs, workers), ignore_index=True)
    return r.drop_duplicates(["user_key", "device_from"]).reset_index(drop=True)


def describe_mismatched(pairs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group, g in pairs.groupby("group", sort=False):
        a = g[g.status != NOT_ASSESSABLE]
        rows.append({"group": group, "pairs": len(g), "assessable": len(a), "concordant": int((a.status == CONCORDANT).sum()),
                     "share_p_below_0.05": float((a.p_value < ALPHA).mean()), "highest_z": float(a.observed_z.max())})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Slow trends
# --------------------------------------------------------------------------

def without_trend(x: np.ndarray, order: np.ndarray, window: int = TREND_WINDOW) -> np.ndarray:
    """``x`` minus its centred running mean, taken in time order. Near the ends the mean uses the answers there are."""
    s = pd.Series(np.asarray(x, dtype=float)[order])
    out = np.empty(len(s))
    # rounded so that equal remainders stay tied when ranked
    out[order] = (s - s.rolling(window, center=True, min_periods=1).mean()).round(9)
    return out


def _median_z(tables: engine.PatientTables, configs: Sequence[int], P: np.ndarray, order: np.ndarray, detrend: bool) -> np.ndarray:
    """The main score for every row of ``P``, with or without trends.

    Days where both records are zero are found before the trend is removed, so each analysis uses the days it always did.
    """
    done: Dict[Tuple, np.ndarray] = {}
    zs = []
    for c in configs:
        d, s, use_filter, keep = tables.per_config[c]
        key = (d.tobytes(), s.tobytes(), use_filter, keep.tobytes())
        if key not in done:
            said = s[P]
            valid = np.broadcast_to(keep, P.shape) & ((d > 0) | (said > 0) if use_filter else True)
            x, y = (without_trend(d, order), without_trend(s, order)[P]) if detrend else (d, said)
            ranks = [rankdata(np.where(valid, v, np.nan), axis=1, nan_policy="omit") for v in (x, y)]
            r = engine._rowwise_pearson(*ranks, valid)
            done[key] = np.where(valid.sum(axis=1) >= engine.MIN_ROWS_FOR_CORRELATION, engine._fisher_z(r), np.nan)
        zs.append(done[key])
    z = keep_perfect(np.array(zs))
    out = np.full(P.shape[0], np.nan)
    some = np.isfinite(z).any(axis=0)
    out[some] = np.nanmedian(z[:, some], axis=0)
    return out


def _trend_person(job: Tuple) -> Tuple[Dict, pd.DataFrame | None]:
    s, key, rep, dev, n_perm, seed = job
    world = as_world(PRIMARY_WORLD)
    row = {"user_key": key, "n_used": 0, "observed_z": np.nan, "z_no_trend": np.nan}
    with definitions.use_definitions(replace(definitions.CURRENT, self_report_top_code=s.top_answer)):
        built = _paired_tables(s, key, rep, dev, world) if s.kind == "paired" else _events_tables(key, rep, dev, world, PRIMARY)
    if built is None or built[0].n_rows == 0:
        return row, None
    tables, order, _, configs = built
    n = row["n_used"] = tables.n_rows
    itself = np.arange(n)[None, :]
    row["observed_z"] = _median_z(tables, configs, itself, order, False)[0]
    row["z_no_trend"] = _median_z(tables, configs, itself, order, True)[0]
    P = block_permutations(order, block_length_for(world.null_scheme, n), seed, range(n_perm))
    z = np.concatenate([_median_z(tables, configs, P[i:i + 1000], order, True) for i in range(0, n_perm, 1000)])
    return row, pd.DataFrame({"patient_id": key, "permutation_idx": range(n_perm), "z": z})


def trend_check(dataset: Dataset, *, n_perm: int | None = None, seed: int = 42, workers: int = 1) -> pd.DataFrame:
    """One row per person: the main score, the score without trends, and its p-value (Bonferroni within the group)."""
    out: List[pd.DataFrame] = []
    for group in dataset.group_names():
        people = dataset.people[dataset.people["group"] == group]
        jobs = [(dataset.settings, int(k), dataset.report[dataset.report.user_key == k].drop(columns="group"),
                 dataset.device[dataset.device.user_key == k], n_perm or permutations_needed(len(people)), seed) for k in people["user_key"]]
        done = _map(_trend_person, jobs, workers)
        t = pd.DataFrame([row for row, _ in done]).set_index("user_key")
        nulls = [null for _, null in done if null is not None]
        if nulls:
            p = permutation_p_values(t["z_no_trend"], pd.concat(nulls, ignore_index=True), null_column="z").set_index("patient_id")
            t["p_no_trend"], t["p_no_trend_bonferroni"] = p["p_value"], p["p_bonferroni"]
        out.append(people.set_index("user_key")[["person", "group"]].join(t).reset_index())
    return pd.concat(out, ignore_index=True)


def _map(f, jobs: Sequence[Tuple], workers: int) -> List:
    if workers <= 1:
        return [f(j) for j in jobs]
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(f, jobs))
