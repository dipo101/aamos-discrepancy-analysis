# AAMOS-00 concordance analysis, v2

Revision of *Characterization of Concordant Users of Smart Inhalers in Asthma* after the JMIR review.
Everything below runs from this repo on a laptop (all 336 worlds in a few hours); no cloud compute.

**Headline.** The concordant users are **190, 294, 473 and 702**, compared with 7 others. Four more (328, 398, 454,
917) have too few answers to be assessed. The result is the same with wider windows, with Pearson, without the Fostair
users and under every reading of duplicate rows. 294 is borderline (0.54 against a cut-off of 0.5).

The October version gave 190, 702 and 917. [One page on what changed](docs/one-pager.md) ·
[Draft registration of the method for new studies](docs/preregistration.md)

> [!IMPORTANT]
> **Three participants (514, 917, 939) use Fostair, which the protocol lists as a relief inhaler, i.e. they are on
> maintenance-and-reliever therapy (MART).** Their device logs maintenance puffs as well as as-needed ones, and 939's
> answers suggest the relief question was read as "as-needed only". None of the three is concordant.
> See [§5](#5-fostair-participants-514-917-939) and question 7 for Kevin.

---

## 1. New terms

The v1 analysis was one pipeline with one set of choices. v2 turns the choices that the reviewer and Kevin
questioned into explicit axes and runs every combination. These are the words used for that.

| Term | Meaning |
|---|---|
| **World** | One complete run of the pipeline under one *span*, one *absence case* and one *duplicate reading*. Named `span=<span>__case=<case>[__dup=<reading>][__null=<test>]`. The main analysis is `span=union__case=A__null=block`; without `__null` the id means v1's plain shuffle. **336 worlds** were run: 4 spans × 12 cases (A, B×10, C) × 7 readings. |
| **Span** | The per-patient date interval inside which raw entries are believed. Entries outside it are removed from *both* sources before anything else happens. |
| · `union` | first entry of either source to last entry of either. Trims nothing. **This is v1.** |
| · `Q` | first to last questionnaire entry. |
| · `D` | first to last device record. Kevin's "more confident of true zero" variant (KT13). |
| · `intersection` | the overlap of Q and D. |
| **Absence case** | What a questionnaire window with **no device records** is taken to mean (reviewer point 4). |
| · `A` | zero puffs. **This is v1.** |
| · `B` | a device-side miss: replace the zero with a draw from Poisson(patient's puff rate × window hours). Ten draws give ten worlds (`k=00…09`). |
| · `C` | unknown: drop the window from that configuration. Complete case. |
| **Duplicate reading** *(new)* | 490 of 2,863 device rows repeat another row exactly (same day, time, medication). Whether a repeat is a second puff or a sync artefact can't be told from the data, so there are seven readings: |
| · `artefact` | drop every repeat. **Primary**, and what v1's observed analysis did (omitted from the world name). |
| · `resolution` | keep repeats at `:00` seconds (records at minute resolution, where two puffs in one minute collapse); drop repeats to the second. |
| · `real` | keep every row. |
| · `anchor30`, `anchor60` | merge puffs within 30 or 60 s of the last *kept* row. |
| · `chain30`, `chain60` | merge puffs within 30 or 60 s of the *previous* row. |
| **Configuration** | One of the 132 combinations of window (11), categorisation method (6) and zero filter (on/off) from the paper. Unchanged. |
| **Look-ahead window** *(new)* | Two of the 11 windows reach past the answer: the fixed 24 h chunk starting 12 h before it (it ends 12 h after) and calendar day 0 (the whole day of the answer). The question asks about *"the past 24 hours"*. |
| **Effective configurations** | Spearman uses ranks, so methods that rank values identically are one analysis. The 132 configurations are **80 distinct analyses** under Spearman (4 method classes × 10 distinct windows × 2 filter settings), **64 without the look-ahead windows**. Under B and C the filter is off, which halves both. |
| **Plausible windows** *(new)* | The five windows that fit "the past 24 hours": last 12, 24 and 36 h; the 24 h ending 12 h before the answer; yesterday. They give **40 distinct analyses** (20 under B and C). Chosen from the wording, not the results. The wider set adds the last 48 h and the 24 h ending 24 h before the answer, as a sensitivity check. The day before yesterday is in neither. |
| **Summary spec** | How per-configuration Z values become one number per patient: configuration set (`plausible` = 40, `plausible_wide` = 56, `effective` = 64, `effective_lookahead` = 80, `all` = 132), correlation (Spearman/Pearson), statistic (mean/median), **minimum rows** per configuration, **patient exclusion**, and whether perfect correlations are kept. **Primary = plausible / Spearman / median, minimum 3 rows, nobody excluded, perfect correlations kept.** |
| **Perfect correlation** | Its Fisher Z is infinite. The median only uses order, so it counts as the highest value (Z of 0.999). The older mean-based scores leave it out. |
| **Minimum rows** *(new)* | A configuration counts only if its correlation used at least that many rows, in the observed data and in every permutation. Grid: 3 (v1; smallest n with a defined correlation), 5 (smallest n at which ρ can reach p < .05), 20 (a correlation at the threshold, Z = 0.5, is itself significant), 37 (80 % power for it). |
| **Centred test** | The permutation p-value counts null draws at least as far from the **null's own mean** as the observed value is. v1 counted draws at least as far from **zero**. See §3. |
| **Block permutation** *(new)* | The answers are put in time order and shuffled in blocks: 7 answers for records of 56 or more, otherwise 4. Shuffling single answers assumes one day says nothing about the next, which gave 10–24 % false alarms instead of 5 % in simulations with clear carry-over. |
| **Not assessable** *(new)* | So few answers that no result could reach significance: 328 (17 answers), 398 (25), 454 (10), 917 (9). Not the same as discordant, so they are left out of the comparison group. |
| **Resampling risk** | For sampled patients, the probability that the Bonferroni decision would differ under the exact p-value; plus how many permutations a risk-bounded sequential rule (Gandy 2009) would have needed. |
| **Concordant** | Unchanged: observed Z ≥ 0.5 **and** Bonferroni-corrected p < 0.05 (α = 0.05/15). |

---

## 2. Pipeline

```mermaid
flowchart TD
    RAW["Raw data<br/>3 timestamped CSVs, SHA-256 verified"]
    DUP["Duplicate reading<br/>7 readings"]
    SPAN["Span<br/>union · Q · D · intersection"]
    JOIN["Window join<br/>per questionnaire row, count device records in its window<br/>11 windows"]
    CASE["Absence case<br/>A zero · B Poisson ×10 · C drop"]
    CAT["Categorise + zero filter<br/>6 methods · filter only under A"]
    CORR["Correlate<br/>Spearman and Pearson → Fisher Z, rows used<br/>132 configurations"]
    OBS["Observed multiverse<br/>patient × 132 Z"]
    PERM["Permutation null<br/>shuffle blocks of self-reports, rerun everything<br/>10,000 draws"]
    SUMM["Summarise<br/>median over the 40 plausible analyses<br/>+ 24 other specs as checks"]
    TEST["Centred permutation test<br/>Bonferroni over assessed patients<br/>resampling risk"]
    CLASS["Classify<br/>Z ≥ 0.5 and p < 0.05, or not assessable<br/>thresholds 0.1–0.9 swept"]
    GRID["Sensitivity grid<br/>336 worlds × 25 specs × 5 thresholds<br/>exact set comparison"]
    DOWN["Downstream comparisons<br/>demographics · temporal · Bland-Altman<br/>only where the set changed"]

    RAW --> DUP --> SPAN --> JOIN --> CASE --> CAT --> CORR
    CORR --> OBS
    CORR --> PERM
    OBS --> SUMM
    PERM --> SUMM
    SUMM --> TEST --> CLASS --> GRID --> DOWN
```

The observed data and the null go through the **same** boxes, so they always see the same rows (v1's did not; §4).
Stages up to **Correlate** are v1's code refactored into one package and pinned to verbatim copies of the v1
implementation (with v1's definitions switched on) by the test suite (691 tests in all). Everything from **Summarise** on is post-processing
over stored per-configuration values and recomputes in seconds.

| Stage | Assumptions worth knowing |
|---|---|
| Window join | Left join: rows come only from questionnaires. Device records on days with no questionnaire never enter a correlation (§6.6 counts them). Missing questionnaires are **excluded**, not zero (the v1 Methods text said zero; the code never did that). All windows are closed at both ends. |
| Absence case | A patient whose span cannot be formed (e.g. no device records under `D`) drops out of that world. |
| Categorise | Self-report codes {0, 1, 3, 5, 9, 12} are **bands**: none, 1–2, 3–4, 5–8, 9–12, **12 or more** (data dictionary). Code 12 goes to Table 2's top band (">12", or M/N for the data-driven methods). v1 put it in 9–12. |
| Correlate | A perfect correlation (\|r\| = 1) is marked as such; the main score counts it as the highest value. |
| Permutation null | Blocks are of consecutive answers, not calendar days. The plain shuffle is kept as a comparison and reproduces v1's random draws index by index. |
| Classify | The threshold is on the raw observed Z, not on distance from the null (open question 2). |

---

## 3. Why the null is not centred on zero

The zero filter drops rows where both signals are zero. After shuffling, a zero self-report that survives is
always paired with a positive device count, which manufactures a *negative* correlation. Null means reach
−1.34 (190), −0.67 (343), −0.50 (702). Under case C the mutual zeros are gone and the null sits at 0 for
every assessable patient, which confirms the mechanism.

v1 asked "is |observed| larger than |null|", which mixes distance from the null with the null's own offset:
patient 190 sat 5 SD above its null yet had p = 0.77. The v1 figure already drew the band around the null's
centre; the code now tests the same way.

---

## 4. What changed from v1

In the order the changes were made. Each effect is the one measured at that step; the last two rows give today's result.

| Change | Why | Effect |
|---|---|---|
| Centred permutation test | §3 | 190, 343, 917 become Bonferroni-significant under the v1 configuration set |
| Ties count as exceedances | an exact patient's p must not depend on rounding | ≤ 1/(n+1) per patient |
| Perfect correlations excluded | scipy sometimes returns 1 − 1 ulp; v1 recorded Z ≈ 18 for 7,850 permutations | null means for 398 and 328 were distorted |
| **Duplicate rows treated alike in observed and null** | v1 dropped them from the observed data but its Cloud Run null kept them | 917's p was 0.012 against the mismatched null; 0.048 against the matched one |
| **Code 12 = "12 or more"**, top band | the questionnaire's top option is a band, not a count | 4 answers (113, 473). Makes the upper-bound hybrid its own Spearman class: 80 effective configurations, not 60 |
| Summary over effective configurations | the mean over 132 counted identical methods several times | 294 and 473 fall from 0.52 / 0.53 to 0.48 / 0.47 |
| **Look-ahead windows out of the primary set** | the question asks about the past 24 hours; those two windows count 42–49 % of their records after the answer | 190 rises from 0.35 to 0.52 and joins; 294 and 473 move to 0.47 / 0.45. Kept as a sensitivity |
| Fixed chunks closed at the end (`≤`) | consistency with the other windows | none on this data |
| Vectorised engine | the join does not depend on the shuffle, so it is computed once | about a minute per world locally |
| **Block permutation test** | days are not independent (§1) | 190, 702, 917 → **190, 702**; 917 has too few answers to be assessed |
| **Median over the plausible windows, perfect correlations kept** | the mean averaged in windows that skip the past 24 hours and dropped perfect matches. In a made-up study it missed 13 of 50 people who report exactly what the device logged; now all 50 are found, with no false calls | 190, 702 → **190, 294, 473, 702** |

The last two changes were made after seeing the first AAMOS-00 results, so AAMOS-00 is the development dataset.

---

## 5. Fostair participants (514, 917, 939)

The protocol lists Fostair among eligible relief inhalers, so these three use it as **maintenance and reliever
therapy** (MART). The smart inhaler then logs maintenance doses too, while the daily question is *"How many puffs of
your relief inhaler ("blue puffer") did you have in the past 24 hours?"*.

| patient | answers | device logged ≥ 3 puffs in the 24 h before the answer | … and the answer was **0** |
|---|---|---|---|
| **939** | 158 | 111 | **40** (36 %) |
| 917 | 9 | 4 | 0 |
| 514 | 54 | 0 | 0 |
| *294 (Ventolin), for comparison* | *173* | *146* | *0* |
| *473 (Ventolin)* | *69* | *21* | *1* |

939 answers "none" on a third of the days on which the device logged three or more puffs, which fits counting
as-needed puffs only. 939 also reports using two relief inhalers.

**Sensitivity.** Excluding the three (Bonferroni over 12) leaves the result unchanged: **190, 294, 473, 702**.
917 cannot be assessed in any case.

---

## 6. Results

Patients with a score (15, of whom 11 are assessable): 113, 190, 294, 328, 343, 398, 447, 454, 473, 514, 625, 701, 702, 917, 939.

### 6.1 Main analysis (`union`, case A, artefact, block test), primary spec

| patient | Z (median of 40) | null mean | distance (null SD) | p Bonf | result |
|---|---|---|---|---|---|
| 702 | 0.98 | −0.50 | 7.7 | 0.0015 | **concordant** |
| 190 | 0.85 | −1.34 | 3.2 | 0.0015 | **concordant** |
| 473 | 0.63 | −0.12 | 5.7 | 0.0015 | **concordant** |
| 294 | 0.54 | −0.01 | 6.3 | 0.0015 | **concordant**, borderline |
| 113 | 0.40 | −0.11 | 6.3 | 0.0015 | no, Z < 0.5 |
| 939 | 0.38 | −0.01 | 3.7 | 0.0030 | no, Z < 0.5 |
| 343, 447, 514, 625, 701 | ≤ 0.20 | | | ≥ 0.37 | no |
| 917, 398, 328, 454 | 1.11, 0.56, 0.17, −0.82 | | | | not assessable |

### 6.2 Sensitivity grid, primary spec, threshold 0.5

| | A (zero) | B (Poisson; concordant in all 10) | C (drop) |
|---|---|---|---|
| union, artefact (main) | 190, 294, 473, 702 | 702 | 294, 473, 702 |
| Q, artefact | 190, 294, 473, 702 | 702 | 294, 473, 702 |
| D, artefact | 294, 473, 702 | 702 | 294, 473, 702 |
| intersection, artefact | 294, 473, 702 | – (702: 9/10) | 294, 473, 702 |
| `real` or `resolution` | as above | – (473: 7–8/10, 702: 5–8/10) | 294, **447**, 473, 702 |
| `anchor30`, `chain30` | as above | 702 | 294, 473, 702 |
| `anchor60`, `chain60` | as above | 702 | 473 |

- **473 is concordant in every A and C world.** 702 is too, except under C with puffs within 60 s merged, where it has
  about 14 days left.
- **190** is concordant only on union and Q under A. On D and intersection it has 19 answers, and under C too little is left to
  give it a score.
- **294** sits at the threshold: 0.54 in the main analysis, 0.48–0.50 under C with the 60 s windows.
- **B:** on artefact, 294, 473 and 702 are significant in 10 of 10 imputations on every span; the imputed counts pull
  294 and 473 just under 0.5 in most of them.

### 6.3 One-at-a-time sensitivities (main world)

| spec | concordant |
|---|---|
| **primary** | **190, 294, 473, 702** |
| wider windows (adds last 48 h and the 24 h ending 24 h before) | the same four |
| Pearson | the same four |
| minimum 5 or 20 rows | the same four |
| Fostair excluded | the same four |
| minimum 37 rows | the same four and 343 |
| mean instead of median | 190, 473, 702 |
| all 8 windows without look-ahead, median | 190, 294, 702 |
| previous primary (those 8 windows, mean) | 190, 702 |
| v1 configuration set (all 132, mean) | 294, 473, 702 |

### 6.4 Threshold sweep (main world, primary spec)

| threshold | 0.1 | 0.25 | 0.5 | 0.75 | 0.9 |
|---|---|---|---|---|---|
| concordant | the four, 113, 939 | the four, 113, 939 | 190, 294, 473, 702 | 190, 702 | 702 |

### 6.5 Permutation count (KT1, KT2)

A Bonferroni decision at α = 0.0033 cannot be reached below ~300 draws. Every concordance call in the A and C worlds
settles by **2,500** draws under the sequential rule, except 447 under C when repeated rows are kept, which needs up to
all 10,000. Two calls could change with more draws: 447 in one C world, and 190 in one case B imputation.

### 6.6 Missingness diagnostics (reviewer point 4, KT14)

- **Non-response is not hiding heavy use.** Device use is *lower* on days without a questionnaire for 14 of 15
  patients (significant for 4); non-response comes in blocks for 9 of 15. Median non-response rate 23 %.
- **Device-only days**, which never enter a correlation: 473 has 40 days / 99 puffs; 917 20 / 64; 939 24 / 70.
- **Mutual zeros** dominate 190, 343 and 702. This is what the zero filter acts on and why those nulls sit far below zero.
- **Duplicates** (`diagnostics/duplicates.csv`): 316 of the 490 repeats are at minute resolution; 155 of the 174
  repeats to the second belong to 939.

---

## 7. Paper updates

| # | Section | Change |
|---|---|---|
| 1 | Methods, multiverse | "132 configurations" → 132 specified, **80 distinct** under Spearman, **40** in the primary set (five plausible windows, with the reason). Table 2: keep the ">12" column; it is the questionnaire's "12 or more" answer |
| 2 | Methods, missing data | Missing questionnaires are excluded, not zero. Duplicate device rows: seven readings, the primary drops them. Report §6.6 |
| 3 | Methods, participants | Fostair = MART for 514, 917, 939; how the relief question interacts with it; exclusion sensitivity (§5) |
| 4 | Methods, test | Centred two-tailed test; null mean and distance per patient; blocks of 7 or 4 answers; four patients not assessable; sequential stopping |
| 5 | Methods, definition | One sentence: median Z over the 40 plausible analyses ≥ 0.5 and Bonferroni p < 0.05; span union, absence case A, duplicates dropped |
| 6 | Results | Headline 190, 294, 473, 702 against 7 others, 4 not assessable; grid (§6.2); one-at-a-time table (§6.3); threshold table (§6.4); B as k of 10 |
| 7 | Sensitivity | Move into Methods and Results; it is the main analysis |
| 8 | Discussion | Exploratory framing; the score was settled after seeing AAMOS-00, so the new studies are the test; 473 is concordant everywhere outside B and 294 is borderline; drop causal wording on Clinical Care Value |
| 9 | Housekeeping | Fill the XX placeholders; hybrid thresholds are per patient; remove unused Pearson outputs |

## 8. Reviewer replies, one line each

| Point | Reply |
|---|---|
| R1 small sample | Agreed; exploratory framing; 4 of the 11 users who can be assessed, and one (473) is stable across every A and C world; two larger studies requested |
| R2 too many analyses | Multiverse reduced to its distinct configurations; clustering and embedding classifier cut; grid reported as marginals |
| R3 arbitrary threshold | Swept 0.1–0.9 (§6.4); median and mean; minimum-rows grid with stated bases (§6.3) |
| R4 absence = zero | Three absence cases × four spans × seven duplicate readings (§6.2); non-response examined directly (§6.6) |
| R5 causality | Wording removed |
| R6 definition ambiguous | One sentence with every choice named (§7, row 5) |
| R7 sensitivity is post hoc | It is now the analysis (§7, row 7) |

Kevin's comments: KT1/2 → §6.5; perfect correlations ("needs more thought") → now kept, §4; KT3 → zero filter off under B and C; KT5 → §7 row 2; KT8 → implemented;
KT11/13 → span axis; KT14 → §6.6; KT16 → exact set comparison in the grid.

---

## 9. Reproduce

```bash
python -m aamos_concordance --verify                              # raw data matches the manifest
python scripts/build_world.py --world span=union__case=A__null=block   # one world, about a minute
python scripts/build_world.py --all --skip-current --discard-null --shard 0/5   # all 336: run shards 0/5 … 4/5 in parallel
python scripts/sensitivity_grid.py                                 # grid and marginals over built worlds
python scripts/missingness_diagnostics.py                          # §6.6
python run_all.py --changed-worlds --skip-sentiment                # downstream comparisons where the set changed
python scripts/run_dataset.py ipredict --check                     # another study, from its settings file
```

Run the tests one file at a time (`python -m pytest -q tests/test_<name>.py`); the largest take about 5 minutes.

## 10. Where things are

| Path | Contents |
|---|---|
| `aamos_concordance/` | the pipeline: `definitions`, `duplicates`, `spans`, `join`, `categorization`, `engine`, `summary`, `sensitivity`, `resampling`, `null_schemes`; `datasets` and `dataset_settings/` for other studies |
| `results/v1/` | frozen published results |
| `results/v2/worlds/<world>/` | `per_config_z.csv` (observed), `summary.csv`, `observed.csv`, `threshold_sweep.csv` |
| `results/v2/sensitivity/` | `grid.csv`, `world_stability.csv`, `spec_stability.csv`, `case_b_stability.csv`, `threshold_curve.csv` |
| `results/v2/sensitivity/shuffle/` | the previous grid, under the plain shuffle |
| `results/v2/diagnostics/` | cell counts, non-response check, duplicates, effective configurations |
| `results/v2/groups/concordant_sets.json` | every set per world and spec; `config.py` reads groups from here |
| `results/v2/comparisons/` | downstream outputs; figures committed for the main analysis and the v1-style baseline only (`run_all.py --world <id>` regenerates others) |
| `tests/oracles/` | verbatim v1 code; the refactor is pinned to it under `use_definitions(V1)` |

Every output has a `.provenance.json` sidecar with the git commit, data hashes and configuration.
