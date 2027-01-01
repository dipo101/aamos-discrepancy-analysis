"""Run the frozen method on any dataset described by :mod:`aamos_concordance.datasets`.

Same steps for everyone, whatever is measured: the person's summary Z is the
median over the primary configurations, perfect correlations included; its p-value comes from the
block-permutation null (:mod:`aamos_concordance.null_schemes`); Bonferroni
counts the people of the same group with a usable Z; concordant means Z at
least 0.5 and corrected p below 0.05. People too short to reach significance
are *not assessable*, which is not the same as discordant.

``events`` datasets use the AAMOS-00 configurations and one of its worlds
(default: the main analysis). ``paired`` datasets have one configuration per
``round_to`` step. AAMOS-00 run through here reproduces its committed
results exactly (``tests/test_datasets.py``).

``score`` picks the main score or one of two sensitivity checks (:data:`SCORES`):
``wide`` adds the last 48 h and the 24 h ending a day before the answer
(``events`` only); ``mean`` averages instead of taking the median. A mean cannot
hold a perfect correlation, whose Fisher Z is infinite, so it leaves those out,
as it does for AAMOS-00.

One person is processed at a time and only one summary number per permutation
is kept, so memory does not grow with the cohort.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import beta, norm

from . import definitions, engine
from .batch import keep_perfect, null_from_per_config
from .configs import generate_param_combinations
from .datasets import REPORT_VALUE, Dataset, DatasetSettings
from .null_schemes import block_length_for
from .pipeline import world_frames
from .summary import ALPHA, DEFAULT_THRESHOLD, MEAN_SPEC, PRIMARY, WIDE_SPEC, SummarySpec, permutation_p_values
from .worlds import PRIMARY_WORLD, WorldSpec, as_world

CONCORDANT, NOT_CONCORDANT, NOT_ASSESSABLE = "concordant", "not concordant", "not assessable"
MIN_PERMUTATIONS = 10_000
SCORES: Dict[str, SummarySpec] = {"main": PRIMARY, "wide": WIDE_SPEC, "mean": MEAN_SPEC}
PERMUTATIONS_PER_PERSON = 100   # five times the 1 / (alpha / n) a Bonferroni decision needs at all


def permutations_needed(n_people: int) -> int:
    return max(MIN_PERMUTATIONS, PERMUTATIONS_PER_PERSON * n_people)


def _paired_tables(s: DatasetSettings, key: int, rep: pd.DataFrame, dev: pd.DataFrame, world: WorldSpec):
    m = rep.merge(dev[["date", "value"]], on="date").sort_values("date", kind="stable")
    d, r = m["value"].to_numpy(float), m[REPORT_VALUE].to_numpy(float)
    keep = np.ones(len(m), dtype=bool)
    step = lambda x, by: x if by == 0 else np.round(x / by) * by  # noqa: E731
    per_config = {j: (step(d, by), step(r, by), False, keep) for j, by in enumerate(s.round_to)}
    tables = engine.PatientTables(patient_id=key, n_rows=len(m), per_config=per_config, world=world)
    return tables, np.arange(len(m)), r, list(per_config)


def definitions_for(s: DatasetSettings) -> definitions.Definitions:
    """How this study's answers are to be read."""
    return replace(definitions.CURRENT, self_report_top_code=s.top_answer, answers_in_bands=not s.typed_counts)


def _events_tables(key: int, rep: pd.DataFrame, dev: pd.DataFrame, world: WorldSpec, spec: SummarySpec):
    q, inh, span = world_frames(world, rep, dev, key)
    if span is None or len(q) == 0:
        return None
    combos = generate_param_combinations()
    tables = engine.precompute_patient(key, q, inh, combos, world=world)
    configs = spec.config_indices_in(world.absence_case)
    if not definitions.ACTIVE.answers_in_bands:    # without bands the categorisation methods are all the same analysis
        configs = [c for c in configs if combos[c]["categorization_method"] == "lower_bound"]
    return tables, engine.chronological_order(q), q[REPORT_VALUE].to_numpy(float), configs


def _person(job: Tuple) -> Dict:
    """One person's observed Z and null summary. Runs in a worker process, so it sets the definitions itself."""
    s, key, rep, dev, world_id, spec, n_perm, seed = job
    world = as_world(world_id)
    out = {"user_key": key, "n_answers": len(rep), "n_used": 0, "observed_z": np.nan, "n_configs": 0, "n_perfect": 0,
           "block_length": None, "attainable_p": np.nan, "null": None}
    with definitions.use_definitions(definitions_for(s)):
        built = _paired_tables(s, key, rep, dev, world) if s.kind == "paired" else _events_tables(key, rep, dev, world, spec)
        if built is None or built[0].n_rows == 0:
            return out
        tables, order, values, configs = built
        out["n_used"] = tables.n_rows
        z = engine.run_patient(tables, np.arange(tables.n_rows, dtype=np.intp)[None, :], [-1], configs)["spearman_z"]
        out["n_perfect"] = int(np.isinf(z).sum())
        z = keep_perfect(z[z.notna()]) if spec.perfect == "keep" else z[np.isfinite(z)]
        out["n_configs"] = len(z)
        if len(z) == 0:
            return out
        out["observed_z"] = float(getattr(z, spec.measure)())
        out["block_length"] = block_length_for(world.null_scheme, tables.n_rows)
        parts = []
        for part, out["attainable_p"] in engine.iter_block_null(tables, order, values, range(n_perm), seed, out["block_length"],
                                                                config_indices=configs):
            parts.append(null_from_per_config(part, perfect=spec.perfect)[["patient_id", "permutation_idx", "n_valid_configs", f"null_{spec.measure}_z"]])
        out["null"] = pd.concat(parts, ignore_index=True)
    return out


def run_dataset(
    dataset: Dataset,
    *,
    world: "WorldSpec | str" = PRIMARY_WORLD,
    score: str = "main",
    groups: Optional[Sequence[str]] = None,
    n_perm: Optional[int] = None,
    seed: int = 42,
    workers: int = 1,
    threshold: float = DEFAULT_THRESHOLD,
) -> pd.DataFrame:
    """One row per person: agreement, p-values and status. Groups are analysed separately."""
    if score not in SCORES:
        raise ValueError(f"score must be one of {tuple(SCORES)}, got {score!r}")
    s, w, spec = dataset.settings, as_world(world), SCORES[score]
    if block_length_for(w.null_scheme, 1) is None:
        raise ValueError("datasets are run with the block-permutation test; use a world with __null=block")
    if s.kind == "paired" and w != PRIMARY_WORLD:
        raise ValueError("worlds describe how device events are read; a paired dataset has none")
    if s.kind == "paired" and score == "wide":
        raise ValueError("a paired dataset has one value per night and no windows, so there are no wider ones")
    tables: List[pd.DataFrame] = []
    for group in groups or dataset.group_names():
        people = dataset.people[dataset.people["group"] == group]
        n = n_perm or permutations_needed(len(people))
        if n + 1 <= len(people) / ALPHA:
            raise ValueError(f"{n} permutations cannot give a significant result for {len(people)} people; "
                             f"use at least {permutations_needed(len(people))}")
        jobs = [(s, int(k), dataset.report[dataset.report.user_key == k].drop(columns="group"),
                 dataset.device[dataset.device.user_key == k], w.world_id, spec, n, seed) for k in people["user_key"]]
        if workers > 1:
            with ProcessPoolExecutor(workers) as ex:
                done = list(ex.map(_person, jobs))
        else:
            done = [_person(j) for j in jobs]
        t = pd.DataFrame([{k: v for k, v in r.items() if k != "null"} for r in done]).set_index("user_key")
        nulls = [r["null"] for r in done if r["null"] is not None]
        columns = ["p_value", "p_bonferroni", "null_mean", "null_std", "resampling_risk", "n_patients_bonferroni"]
        if nulls:
            p = permutation_p_values(t["observed_z"], pd.concat(nulls, ignore_index=True), null_column=f"null_{spec.measure}_z").set_index("patient_id")
            t = t.join(p[columns])
        else:
            t[columns] = np.nan
        reachable = t["attainable_p"] * t["n_patients_bonferroni"] < ALPHA
        concordant = (t["observed_z"] >= threshold) & (t["p_bonferroni"] < ALPHA)
        t["status"] = np.where(concordant, CONCORDANT, np.where(reachable, NOT_CONCORDANT, NOT_ASSESSABLE))
        t["reason"] = np.where(t["status"] != NOT_ASSESSABLE, "", np.where(
            t["n_used"] < 3, "fewer than 3 usable answers", np.where(
                t["observed_z"].notna(), "too few answers to reach significance", np.where(
                    t["n_perfect"] > 0, "every analysis matches perfectly, which a mean cannot use", "device or answers never vary"))))
        t["n_permutations"] = n
        tables.append(people.set_index("user_key")[["person", "group"]].join(t).reset_index())
    return pd.concat(tables, ignore_index=True)


def describe(result: pd.DataFrame) -> pd.DataFrame:
    """Per group: how many people have each status, and the share concordant among those who can be assessed (exact 95 % CI)."""
    rows = []
    for group, g in result.groupby("group", sort=False):
        k, n = int((g.status == CONCORDANT).sum()), int((g.status != NOT_ASSESSABLE).sum())
        rows.append({"group": group, "people": len(g), "assessable": n, "concordant": k,
                     "share": k / n if n else np.nan,
                     "share_low": (beta.ppf(0.025, k, n - k + 1) if k else 0.0) if n else np.nan,
                     "share_high": (beta.ppf(0.975, k + 1, n - k) if k < n else 1.0) if n else np.nan,
                     "median_answers": float(g.n_used.median())})
    return pd.DataFrame(rows)


def _wilson(k: int, n: int) -> Tuple[float, float]:
    z2 = norm.ppf(0.975) ** 2
    middle, half = k + z2 / 2, np.sqrt(z2 * (k * (n - k) / n + z2 / 4))
    return (middle - half) / (n + z2), (middle + half) / (n + z2)


def compare_groups(summary: pd.DataFrame, primary: str) -> pd.DataFrame:
    """Each other group against the primary one: difference in the share concordant, with Newcombe's 95 % interval.

    Newcombe (1998, method 10) joins the two Wilson intervals, so it holds for small groups and shares near 0 or 1.
    Takes the table from :func:`describe`.
    """
    s = summary.set_index("group")
    rows = []
    for group in s.index.drop(primary):
        (k1, n1), (k0, n0) = ((int(s.concordant[g]), int(s.assessable[g])) for g in (group, primary))
        row = {"group": group, "compared_with": primary, "difference": np.nan, "low": np.nan, "high": np.nan}
        if n1 and n0:
            p1, p0, (l1, u1), (l0, u0) = k1 / n1, k0 / n0, _wilson(k1, n1), _wilson(k0, n0)
            d = p1 - p0
            row |= {"difference": d, "low": d - np.hypot(p1 - l1, u0 - p0), "high": d + np.hypot(u1 - p1, p0 - l0)}
        rows.append(row)
    return pd.DataFrame(rows)
