"""From a world's per-config Z table and null parquet to its summary and concordant set.

This is the post-processing step of the pipeline, factored out of the
Cloud Run aggregator so that it runs identically for every world and can be
tested against the frozen v1 tables (``tests/test_summary.py``).

A summary is computed under a :class:`SummarySpec`: which configuration
set (``all`` = 132; ``effective`` = one per structural class (80 for
Spearman, 60 under the v1 definitions; 120 for Pearson) with the
look-ahead windows excluded (64 / 96); ``effective_lookahead`` = the same with them
kept, see :mod:`aamos_concordance.configs`), which correlation type, which
statistic (mean or median), the minimum rows a configuration needs to count
(``min_rows``, :data:`MIN_ROWS_GRID`) and which patients are excluded
(``exclude``, :data:`PATIENT_EXCLUSIONS`). :data:`PRIMARY` is
``effective / spearman / mean`` with v1's minimum of 3 rows and no
exclusion; the v1 publication used ``all / spearman / mean``
(:data:`V1_SPEC`). :data:`SENSITIVITY_SPECS` vary one of ``min_rows`` and
``exclude`` at a time around the primary. A world's
summary table carries every spec whose null distribution is available, so
the choice of primary is a one-line constant, not a rerun. The null for a
spec other than ``all/spearman`` requires the per-configuration null table
(``null_per_config.parquet``); the v1 null only has ``all/spearman``
summaries.

Definitions (v1's, apart from the configuration set and the centred p-value):

* The **observed statistic** for a patient is the mean (or median) of the
  *finite* Fisher Z values across the spec's configurations. Non-finite Z
  (a rho of exactly ±1, or an undefined correlation) is excluded.
* The **permutation p-value** is two-tailed *about the null's own centre*,
  with the +1 correction:
  ``(#{|null - null_mean| >= |observed - null_mean|} + 1) / (n_perm + 1)``.
  The pipeline applied to permuted data does not give a null centred on
  zero: the zero filter drops rows where both signals are zero, so among the
  survivors a shuffled zero self-report is always paired with a positive
  device count, which manufactures a negative correlation (null means of
  -0.5 or lower for some patients). v1 compared ``|null| >= |observed|``,
  which counts ordinary negative null draws as "at least as extreme" as a
  large positive observed value and answers a different question from the
  null-band figure and the Methods text. The centred rule is what the
  figure draws. ``null_mean`` and ``observed_distance_sd`` (how many null
  standard deviations the observed value sits from the null centre) are
  reported alongside so the shift is visible.
* **Bonferroni** multiplies by the number of patients with a valid observed
  statistic and a non-empty null, capped at 1.
* ``n_ties_at_observed`` counts null values whose distance from the centre is
  within 1e-12 of the observed distance. Ties count as exceedances: a null
  value that reproduces the observed statistic (the identity permutation
  in an exact enumeration, or a permutation that happens to coincide) is
  "at least as extreme", and the comparison must not depend on the last
  bit of a value that has been through a CSV. Before this rule an exact
  patient's p-value could move by ``n_ties / (n_perm + 1)`` between an
  in-memory build and a re-summarise from disk.
  These arise when a permutation reproduces the observed arrangement (few
  distinct permutations for small-n patients). They are counted as extreme,
  but whether a tie registers as equal depends on the last bit of the
  observed statistic, so a p-value with ties > 0 is uncertain by
  ``n_ties / (n_perm + 1)``. The v2 plan's exact enumeration for small-n
  patients removes this.
* **Minimum rows**: a configuration counts towards a patient's statistic
  only if its correlation used at least ``min_rows`` rows, in the observed
  data (``sample_size``) and, separately, in each permutation (``n_rows`` of
  the per-config null; the zero filter makes it vary between permutations).
  The grid's bases: 3 is the smallest n for which a correlation is defined
  (v1); 5 the smallest at which a rank correlation can reach p < .05
  (exact p = 2/5! = 0.017); 20 the smallest at which a correlation at the
  threshold (Z = 0.5) is itself significant, sqrt((n - 3) / 1.06) * 0.5 >= 1.96
  with the Fieller, Hartley & Pearson (1957) variance 1.06 / (n - 3); 37 the
  n for 80 % power to detect it, 1.06 * ((1.96 + 0.84) / 0.5)^2 + 3 = 36.3.
* **Patient exclusion** removes patients from the summary before the
  p-values, so the Bonferroni n shrinks with them. ``fostair`` excludes the
  three participants whose relief inhaler is Fostair (514, 917, 939): under
  maintenance-and-reliever therapy the device counts maintenance puffs that
  the relief question may not.
* A patient is **concordant** when the observed statistic is at least the
  threshold (0.5 in v1) *and* the Bonferroni-corrected p-value is below 0.05.
* For sampled (non-exact) nulls, ``resampling_risk`` is the probability that
  the Bonferroni decision would differ under the exact p-value, and
  ``n_perm_sequential`` the permutations a risk-bounded sequential rule would
  have needed (:mod:`aamos_concordance.resampling`). The p-value itself
  always uses the full sample.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from .configs import CONFIG_SETS, attach_config_idx, config_indices_for
from .permutation import CORRELATION_TYPES
from .resampling import resampling_risk, sequential_stopping
from .worlds import MEASURES

DEFAULT_THRESHOLD = 0.5
ALPHA = 0.05
DEFAULT_THRESHOLDS = (0.1, 0.25, 0.5, 0.75, 0.9)


MIN_ROWS_FOR_CORRELATION_V1 = 3
MIN_ROWS_GRID = (3, 5, 20, 37)
PATIENT_EXCLUSIONS: Dict[str, tuple] = {"none": (), "fostair": (514, 917, 939)}


@dataclass(frozen=True)
class SummarySpec:
    """Which configurations, which correlation, which statistic, minimum rows, excluded patients."""

    config_set: str = "effective"
    correlation_type: str = "spearman"
    measure: str = "mean"
    min_rows: int = MIN_ROWS_FOR_CORRELATION_V1
    exclude: str = "none"
    perfect: str = "drop"

    def __post_init__(self):
        if self.config_set not in CONFIG_SETS:
            raise ValueError(f"config_set must be one of {CONFIG_SETS}, got {self.config_set!r}")
        if self.correlation_type not in CORRELATION_TYPES:
            raise ValueError(f"correlation_type must be one of {CORRELATION_TYPES}, got {self.correlation_type!r}")
        if self.measure not in MEASURES:
            raise ValueError(f"measure must be one of {MEASURES}, got {self.measure!r}")
        if int(self.min_rows) < MIN_ROWS_FOR_CORRELATION_V1:
            raise ValueError(f"min_rows must be at least {MIN_ROWS_FOR_CORRELATION_V1}, got {self.min_rows!r}")
        object.__setattr__(self, "min_rows", int(self.min_rows))
        if self.exclude not in PATIENT_EXCLUSIONS:
            raise ValueError(f"exclude must be one of {tuple(PATIENT_EXCLUSIONS)}, got {self.exclude!r}")
        if self.perfect not in ("drop", "keep"):
            raise ValueError(f"perfect must be 'drop' or 'keep', got {self.perfect!r}")
        if self.perfect == "keep" and self.measure != "median":
            raise ValueError("perfect correlations have an infinite Fisher Z, so only a median can keep them")

    @property
    def _suffix(self) -> str:
        """Non-default options as ``/min_rows=N``, ``/exclude=X`` and ``/perfect=keep`` (empty for the defaults)."""
        out = ""
        if self.min_rows != MIN_ROWS_FOR_CORRELATION_V1:
            out += f"/min_rows={self.min_rows}"
        if self.exclude != "none":
            out += f"/exclude={self.exclude}"
        if self.perfect != "drop":
            out += f"/perfect={self.perfect}"
        return out

    @property
    def null_key(self) -> str:
        """Identifies the null distribution a spec needs (statistic and exclusion are applied afterwards)."""
        mr = f"/min_rows={self.min_rows}" if self.min_rows != MIN_ROWS_FOR_CORRELATION_V1 else ""
        return f"{self.config_set}/{self.correlation_type}{mr}" + ("" if self.perfect == "drop" else f"/perfect={self.perfect}")

    @property
    def key(self) -> str:
        return f"{self.config_set}/{self.correlation_type}/{self.measure}{self._suffix}"

    @property
    def excluded_patients(self) -> tuple:
        return PATIENT_EXCLUSIONS[self.exclude]

    @classmethod
    def parse(cls, key: str) -> "SummarySpec":
        parts = key.split("/")
        if len(parts) < 3:
            raise ValueError(f"not a summary spec: {key!r} (expected config_set/correlation_type/measure[/option=value...])")
        options = {}
        for part in parts[3:]:
            name, sep, value = part.partition("=")
            if not sep or name not in ("min_rows", "exclude", "perfect") or name in options:
                raise ValueError(f"not a summary spec: {key!r} (bad option {part!r})")
            options[name] = int(value) if name == "min_rows" else value
        return cls(*parts[:3], **options)

    @property
    def config_indices(self) -> List[int]:
        """Configuration indices under absence case A (the baseline)."""
        return config_indices_for(self.config_set, self.correlation_type)

    def config_indices_in(self, absence_case: str) -> List[int]:
        """Configuration indices in a world with the given absence case (B/C collapse the filter axis)."""
        return config_indices_for(self.config_set, self.correlation_type, absence_case)

    def __str__(self) -> str:
        return self.key


PRIMARY = SummarySpec("plausible", "spearman", "median", perfect="keep")
V1_SPEC = SummarySpec("all", "spearman", "mean")
PREVIOUS_PRIMARY = SummarySpec("effective", "spearman", "mean")  # until 2026-12-28; the archived shuffle grid uses it


def _one_option_at_a_time(spec: SummarySpec) -> List[SummarySpec]:
    return ([replace(spec, min_rows=n) for n in MIN_ROWS_GRID if n != spec.min_rows]
            + [replace(spec, exclude=x) for x in PATIENT_EXCLUSIONS if x != spec.exclude])


BASE_SPECS = [SummarySpec(c, t, m) for c in ("all", "effective", "effective_lookahead") for t in CORRELATION_TYPES for m in MEASURES]
PREVIOUS_SPECS = BASE_SPECS + _one_option_at_a_time(PREVIOUS_PRIMARY)
# Around the primary: the wider windows, the mean (which cannot keep perfect matches), every non-look-ahead
# window, Pearson, then the minimum rows and the exclusion.
WIDE_SPEC, MEAN_SPEC = replace(PRIMARY, config_set="plausible_wide"), SummarySpec("plausible", "spearman", "mean")
SENSITIVITY_SPECS = [WIDE_SPEC, MEAN_SPEC, replace(PRIMARY, config_set="effective"), replace(PRIMARY, correlation_type="pearson"),
                     *_one_option_at_a_time(PRIMARY)]
ALL_SPECS = [PRIMARY, *SENSITIVITY_SPECS, *PREVIOUS_SPECS]
# Null values whose distance from the centre is this close to the observed
# distance are ties; they count as exceedances (see module docstring).
TIE_TOLERANCE = 1e-12


def observed_statistics(
    per_config: pd.DataFrame,
    z_column: str = "spearman_z",
    config_indices: Optional[Sequence[int]] = None,
    *,
    min_rows: int = MIN_ROWS_FOR_CORRELATION_V1,
    exclude: Iterable[int] = (),
    perfect: str = "drop",
) -> pd.DataFrame:
    """Per-patient mean and median of finite Z, plus the count of finite configs.

    ``config_indices`` restricts to a configuration set (``None`` = all).
    ``min_rows`` drops configurations whose ``sample_size`` is below it;
    ``exclude`` drops patients; ``perfect="keep"`` counts perfect correlations.

    Computed per patient with ``Series.mean()`` / ``Series.median()`` on the
    finite subset, exactly as v1's ``create_summary_statistics`` did. The
    summation order matters: a groupby aggregate can differ in the last ulp,
    and when a null distribution contains permutations that reproduce the
    observed arrangement exactly (small-n patients with few distinct
    permutations) the ``|null| >= |observed|`` tie count, and hence the
    p-value, flips on that ulp.
    """
    if config_indices is not None:
        per_config = attach_config_idx(per_config)
        per_config = per_config[per_config["config_idx"].isin(list(config_indices))]
    exclude = set(int(x) for x in exclude)
    if exclude:
        per_config = per_config[~per_config["user_key"].isin(exclude)]
    if perfect == "keep":
        from .batch import keep_perfect
        per_config = per_config.assign(**{z_column: keep_perfect(per_config[z_column])})
    rows = []
    for pid, g in per_config.groupby("user_key", sort=True):
        if min_rows > MIN_ROWS_FOR_CORRELATION_V1:
            g = g[g["sample_size"] >= min_rows]  # a patient left with no configs stays, with NaN
        valid = g.loc[np.isfinite(g[z_column]), z_column]
        rows.append({
            "patient_id": pid,
            "mean": valid.mean() if len(valid) > 0 else np.nan,
            "median": valid.median() if len(valid) > 0 else np.nan,
            "n_valid": int(len(valid)),
        })
    return pd.DataFrame(rows, columns=["patient_id", "mean", "median", "n_valid"])


def permutation_p_values(
    observed: pd.Series,
    null: pd.DataFrame,
    *,
    null_column: str,
    n_patients: Optional[int] = None,
    exact_patients: Optional[Iterable[int]] = None,
) -> pd.DataFrame:
    """Two-tailed permutation p-values for ``observed`` (indexed by patient id).

    ``null`` needs ``patient_id`` and ``null_column`` (and optionally
    ``n_valid_configs``). ``n_patients`` defaults to the number of patients
    that have both a finite observed value and a non-empty null, which is
    what the v1 aggregator used for Bonferroni. ``exact_patients`` marks
    patients whose null is an exact enumeration: their resampling risk is
    zero and no sequential stopping applies. For the others the Monte Carlo
    resampling risk of the Bonferroni decision and the post-hoc sequential
    stopping point are reported (see :mod:`aamos_concordance.resampling`);
    the null must then be ordered by ``permutation_idx``.
    """
    rows: List[Dict] = []
    exact = set(int(p) for p in exact_patients) if exact_patients is not None else set()
    if "permutation_idx" in null.columns:
        null = null.sort_values(["patient_id", "permutation_idx"], kind="stable")
    grouped = {pid: g for pid, g in null.groupby("patient_id")}
    eligible = [pid for pid, z in observed.items() if pd.notna(z) and pid in grouped and grouped[pid][null_column].notna().any()]
    n_pat = n_patients if n_patients is not None else len(eligible)
    alpha_bonf = ALPHA / n_pat if n_pat else np.nan

    for pid in eligible:
        z = float(observed[pid])
        g = grouped[pid]
        null_values = g[null_column].dropna().to_numpy(float)
        n_perms = len(null_values)
        centre = float(np.mean(null_values))
        null_sd = float(np.std(null_values))
        dist_null = np.abs(null_values - centre)
        dist_obs = abs(z - centre)
        exceed = dist_null >= dist_obs - TIE_TOLERANCE   # ties (within rounding) count as exceedances
        n_extreme = int(np.sum(exceed))
        n_ties = int(np.sum(np.abs(dist_null - dist_obs) <= TIE_TOLERANCE))
        p = (n_extreme + 1) / (n_perms + 1)
        p_bonf = min(p * n_pat, 1.0)
        if int(pid) in exact:
            risk, seq = 0.0, None
        else:
            risk = resampling_risk(n_extreme, n_perms, alpha_bonf)
            seq = sequential_stopping(exceed, alpha_bonf)
        rows.append({
            "patient_id": pid,
            "observed_z": z,
            "observed_distance_sd": (z - centre) / null_sd if null_sd > 0 else np.nan,
            "n_permutations": n_perms,
            "n_ties_at_observed": n_ties,
            "avg_valid_configs": float(g["n_valid_configs"].mean()) if "n_valid_configs" in g else np.nan,
            "p_value": p,
            "p_bonferroni": p_bonf,
            "significant_uncorrected": p < ALPHA,
            "significant_bonferroni": p_bonf < ALPHA,
            "null_mean": centre,
            "null_std": null_sd,
            "null_q025": float(np.percentile(null_values, 2.5)),
            "null_q975": float(np.percentile(null_values, 97.5)),
            "n_patients_bonferroni": n_pat,
            "null_is_exact": int(pid) in exact,
            "resampling_risk": risk,
            "sequential_stopped": (seq.stopped if seq else False),
            "n_perm_sequential": (seq.n_at_stop if seq else n_perms),
            "sequential_matches_full": (seq.matches_full_sample if seq and seq.stopped else (True if seq is None else np.nan)),
        })
    return pd.DataFrame(rows)


def null_sources_for(
    legacy_null: Optional[pd.DataFrame] = None,
    per_config_null: Optional[pd.DataFrame] = None,
    absence_case: str = "A",
    specs: Iterable[SummarySpec] = ALL_SPECS,
) -> Dict[str, pd.DataFrame]:
    """Map each null key that ``specs`` need and the inputs can provide to its per-permutation null table.

    ``legacy_null`` is the v1-style summary parquet (``null_mean_z`` etc. over
    all 132 Spearman configurations) and provides only ``all/spearman``.
    ``per_config_null`` is the per-configuration table and provides every
    key, except a minimum above 3 rows when it has no ``n_rows`` column
    (nulls built before the counts were recorded). When both are given the
    per-config table wins for ``all/spearman``.
    """
    from .batch import null_from_per_config  # local import: batch imports permutation, not summary

    sources: Dict[str, pd.DataFrame] = {}
    if legacy_null is not None:
        sources[V1_SPEC.null_key] = legacy_null
    if per_config_null is not None:
        has_counts = "n_rows" in per_config_null.columns
        needed = {sp.null_key: sp for sp in specs}
        for key, sp in needed.items():
            if sp.min_rows > MIN_ROWS_FOR_CORRELATION_V1 and not has_counts:
                continue
            sources[key] = null_from_per_config(
                per_config_null, correlation_type=sp.correlation_type,
                config_indices=config_indices_for(sp.config_set, sp.correlation_type, absence_case),
                min_rows=sp.min_rows, perfect=sp.perfect)
    return sources


def build_world_summary(
    per_config: pd.DataFrame,
    null: Optional[pd.DataFrame] = None,
    *,
    null_sources: Optional[Dict[str, pd.DataFrame]] = None,
    specs: Iterable[SummarySpec] = ALL_SPECS,
    measures: Optional[Iterable[str]] = None,
    absence_case: str = "A",
    exact_patients: Optional[Iterable[int]] = None,
) -> pd.DataFrame:
    """Long summary table with one row per (patient, spec) for every spec whose null is available.

    ``null`` is the legacy all/spearman null (kept for the v1 call signature);
    ``null_sources`` is the general form from :func:`null_sources_for`.
    ``absence_case`` selects the effective configuration set (the filter axis
    is inert under B/C). Specs with no null source are skipped with a
    warning, never fabricated.
    """
    if null_sources is None:
        null_sources = null_sources_for(legacy_null=null)
    if measures is not None:  # legacy keyword: restrict statistics
        specs = [sp for sp in specs if sp.measure in set(measures)]

    parts = []
    skipped = []
    for spec in specs:
        if spec.null_key not in null_sources:
            skipped.append(spec.key)
            continue
        indices = spec.config_indices_in(absence_case)
        obs = observed_statistics(per_config, f"{spec.correlation_type}_z", indices,
                                  min_rows=spec.min_rows, exclude=spec.excluded_patients, perfect=spec.perfect).set_index("patient_id")
        null = null_sources[spec.null_key]
        if spec.excluded_patients:
            null = null[~null["patient_id"].isin(spec.excluded_patients)]
        table = permutation_p_values(obs[spec.measure], null, null_column=f"null_{spec.measure}_z",
                                     exact_patients=exact_patients)
        if table.empty:
            continue
        _insert_spec_columns(table, spec)
        table["n_valid_configs_observed"] = table["patient_id"].map(obs["n_valid"]).astype(int)
        table["n_configs_in_set"] = len(indices)
        parts.append(table)
    if skipped:
        warnings.warn(f"No null distribution for summary specs {skipped}; they are omitted.", stacklevel=2)
    if not parts:
        raise ValueError("No summary could be built: no spec has a null distribution.")
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values([*SPEC_COLUMNS, "p_value", "patient_id"], kind="stable").reset_index(drop=True)


SPEC_COLUMNS = ["config_set", "correlation_type", "measure", "min_rows", "exclude", "perfect"]


def _insert_spec_columns(table: pd.DataFrame, spec: SummarySpec) -> None:
    for i, col in enumerate(SPEC_COLUMNS, start=1):
        table.insert(i, col, getattr(spec, col))


def observed_table(per_config: pd.DataFrame, specs: Iterable[SummarySpec] = ALL_SPECS, absence_case: str = "A") -> pd.DataFrame:
    """Observed statistics under every spec, with no p-values.

    Needs only the observed per-config table, so it is available for every
    world immediately, including specs whose null has not been generated.
    """
    parts = []
    for spec in specs:
        indices = spec.config_indices_in(absence_case)
        obs = observed_statistics(per_config, f"{spec.correlation_type}_z", indices,
                                  min_rows=spec.min_rows, exclude=spec.excluded_patients, perfect=spec.perfect)
        obs = obs.rename(columns={spec.measure: "observed_z"})[["patient_id", "observed_z", "n_valid"]]
        _insert_spec_columns(obs, spec)
        obs["n_configs_in_set"] = len(indices)
        parts.append(obs.rename(columns={"n_valid": "n_valid_configs_observed"}))
    return pd.concat(parts, ignore_index=True)


def _spec_frame(summary: pd.DataFrame) -> pd.DataFrame:
    """The spec columns of a summary; tables written before an option existed get its default."""
    cols = summary.reindex(columns=SPEC_COLUMNS)
    cols["min_rows"] = cols["min_rows"].fillna(MIN_ROWS_FOR_CORRELATION_V1).astype(int)
    cols["exclude"] = cols["exclude"].fillna("none")
    cols["perfect"] = cols["perfect"].fillna("drop")
    return cols


def available_specs(summary: pd.DataFrame) -> List[SummarySpec]:
    keys = _spec_frame(summary).drop_duplicates()
    return [SummarySpec(*row) for row in keys.itertuples(index=False)]


def select(summary: pd.DataFrame, spec: SummarySpec) -> pd.DataFrame:
    """Rows of ``summary`` for one spec, or an empty frame if that spec is absent."""
    f = _spec_frame(summary)
    m = np.ones(len(summary), dtype=bool)
    for col in SPEC_COLUMNS:
        m &= (f[col] == getattr(spec, col)).to_numpy()
    return summary[m]


def concordant_set(summary: pd.DataFrame, spec: "SummarySpec | str", threshold: float = DEFAULT_THRESHOLD) -> List[int]:
    """Patients with observed Z >= threshold AND Bonferroni-significant under ``spec``."""
    sp = spec if isinstance(spec, SummarySpec) else SummarySpec.parse(spec)
    s = select(summary, sp)
    hit = s[(s["observed_z"] >= threshold) & s["significant_bonferroni"]]
    return sorted(int(p) for p in hit["patient_id"])


def derive_concordant_sets(summary: pd.DataFrame, threshold: float = DEFAULT_THRESHOLD) -> Dict[str, List[int]]:
    """``{spec.key: [patients]}`` for every spec present in ``summary``."""
    return {sp.key: concordant_set(summary, sp, threshold) for sp in available_specs(summary)}


def threshold_sweep(
    summary: pd.DataFrame,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    specs: Optional[Iterable[SummarySpec]] = None,
) -> pd.DataFrame:
    """Concordant set under every (spec, threshold): one row each with the set and its size.

    Re-thresholding is free: significance does not depend on the threshold,
    only the Z cut does.
    """
    rows = []
    for sp in (specs if specs is not None else available_specs(summary)):
        for t in thresholds:
            members = concordant_set(summary, sp, t)
            rows.append({**{c: getattr(sp, c) for c in SPEC_COLUMNS},
                         "threshold": t, "n_concordant": len(members), "concordant": " ".join(map(str, members))})
    return pd.DataFrame(rows)


def assessed_patients(summary: pd.DataFrame) -> List[int]:
    """Patients with a valid observed statistic and a null distribution (the v1 'assessed' 15)."""
    return sorted(int(p) for p in summary["patient_id"].unique())


def to_v1_measure_table(summary: pd.DataFrame, measure: str, spec: Optional[SummarySpec] = None) -> pd.DataFrame:
    """Reshape one measure into the column layout of v1's ``permutation_test_results.csv``.

    ``spec`` defaults to the v1 spec's configuration set and correlation type
    (all/spearman) with ``measure`` substituted.
    """
    sp = spec if spec is not None else SummarySpec(V1_SPEC.config_set, V1_SPEC.correlation_type, measure)
    s = select(summary, sp).copy()
    measure = sp.measure
    s = s.rename(columns={
        "observed_z": f"observed_{measure}_z",
        "null_mean": f"null_{measure}_mean", "null_std": f"null_{measure}_std",
        "null_q025": f"null_{measure}_q025", "null_q975": f"null_{measure}_q975",
    })
    cols = ["patient_id", f"observed_{measure}_z", "n_permutations", "avg_valid_configs", "p_value", "p_bonferroni",
            "significant_uncorrected", "significant_bonferroni",
            f"null_{measure}_mean", f"null_{measure}_std", f"null_{measure}_q025", f"null_{measure}_q975"]
    return s[cols].sort_values(["p_value", "patient_id"], kind="stable").reset_index(drop=True)
