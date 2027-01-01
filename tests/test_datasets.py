"""Per-dataset settings: AAMOS-00 is reproduced exactly, and other studies' formats load or fail clearly."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from aamos_concordance import pipeline, summary as summary_module
from aamos_concordance.dataset_run import CONCORDANT, NOT_ASSESSABLE, NOT_CONCORDANT, SCORES, compare_groups, describe, permutations_needed, run_dataset
from aamos_concordance.datasets import SETTINGS_DIR, Columns, DatasetError, DatasetSettings, load_dataset, read_settings
from aamos_concordance.definitions import CURRENT
from aamos_concordance.summary import MEAN_SPEC, PRIMARY, WIDE_SPEC, select
from aamos_concordance.worlds import PRIMARY_WORLD, world_dir

# --------------------------------------------------------------------------
# Made-up studies, written the way real ones arrive
# --------------------------------------------------------------------------

BANDS = {"None": 0, "1 to 2": 1, "3 to 4": 3, "5 to 8": 5, "9 to 12": 9, "More than 12": 12}


def _band(n):
    return next(k for k, lo in reversed(list(BANDS.items())) if n >= lo) if n else "None"


def write_inhaler_study(folder, n_people=8, days=70, seed=0):
    """Dates, text ids, labelled answers, a preventer sensor to ignore. Even-numbered people report what they took."""
    g = np.random.default_rng(seed)
    q, dev = [], []
    for p in range(n_people):
        start, spell = pd.Timestamp("2025-03-01") + pd.Timedelta(days=int(g.integers(60))), 0.0
        for d in range(days):
            spell = 0.6 * spell + g.normal()
            n = int(g.poisson(np.exp(0.5 + 0.8 * spell)))
            for h in g.uniform(0, 21, n):
                dev.append((f"P-{p:03d}", start + pd.Timedelta(days=d, hours=float(h)), "salbutamol"))
            dev.append((f"P-{p:03d}", start + pd.Timedelta(days=d, hours=8), "symbicort"))
            if g.random() < 0.85:
                said = n if p % 2 == 0 else int(g.poisson(2.0))
                q.append((f"P-{p:03d}", start + pd.Timedelta(days=d, hours=22), _band(said)))
    pd.DataFrame(q, columns=["subject", "answered_at", "rescue"]).to_csv(folder / "diary.csv", index=False)
    pd.DataFrame(dev, columns=["subject", "actuated_at", "drug"]).sample(frac=1, random_state=1).to_csv(folder / "sensor.csv", index=False)
    return DatasetSettings(
        name="made-up inhaler", kind="events", description="", unit="puffs", answer_values=BANDS, top_answer=12,
        report=Columns("diary.csv", "subject", datetime="answered_at", value="rescue"),
        device=Columns("sensor.csv", "subject", datetime="actuated_at", name="drug", keep={"drug": ("salbutamol",)}))


def write_sleep_study(folder, n_people=12, nights=35, seed=0):
    """Hours in the diary, minutes on the wearable, two arms, missing nights. Even-numbered people are accurate."""
    g = np.random.default_rng(seed)
    q, dev = [], []
    for p in range(n_people):
        base, x = g.normal(6.5, 0.7), 0.0
        for d in range(1, nights + 1):
            x = 0.3 * x + g.normal(0, 1.1)
            true = float(np.clip(base + x, 1, 12))
            said = true + g.normal(0, 0.3) if p % 2 == 0 else base + g.normal(0, 1.1)
            if g.random() < 0.85:
                q.append((p + 1, d, round(float(np.clip(said, 0, 14)) * 4) / 4, "control" if p % 4 < 2 else "feedback"))
            if g.random() < 0.92:
                dev.append((p + 1, d, round(true * 60)))
    pd.DataFrame(q, columns=["id", "night", "tst_diary", "arm"]).to_csv(folder / "diary.csv", index=False)
    pd.DataFrame(dev, columns=["id", "night", "tst_min"]).to_csv(folder / "fitbit.csv", index=False)
    return DatasetSettings(
        name="made-up sleep", kind="paired", description="", unit="hours", primary_group="control", round_to=(0.5, 1),
        report=Columns("diary.csv", "id", day="night", value="tst_diary", group="arm"),
        device=Columns("fitbit.csv", "id", day="night", value="tst_min", scale=1 / 60))


# --------------------------------------------------------------------------
# AAMOS-00
# --------------------------------------------------------------------------

def test_aamos_settings_say_what_the_code_already_assumes():
    s = read_settings("aamos00")
    assert list(s.people) == pipeline.DEFAULT_PATIENTS
    assert s.exclusions["fostair"] == summary_module.PATIENT_EXCLUSIONS["fostair"]
    assert s.top_answer == CURRENT.self_report_top_code and not s.unfinished


@pytest.mark.parametrize("score, concordant", [("main", [190, 294, 473, 702]), ("wide", [190, 294, 473, 702]), ("mean", [190, 473, 702])])
def test_aamos_through_the_new_path_reproduces_the_committed_results(data_dir, score, concordant):
    r = run_dataset(load_dataset(read_settings("aamos00"), data_dir), score=score, workers=4).set_index("user_key")
    c = select(pd.read_csv(world_dir(PRIMARY_WORLD) / "summary.csv"), SCORES[score]).set_index("patient_id")
    r = r.loc[c.index]
    for col in ("observed_z", "p_value", "p_bonferroni", "null_mean", "null_std", "attainable_p", "resampling_risk"):
        assert np.allclose(r[col].astype(float), c[col], rtol=0, atol=1e-12), col
    assert sorted(r.index[r.status == CONCORDANT]) == concordant
    assert sorted(r.index[r.status == NOT_ASSESSABLE]) == [328, 398, 454, 917]


# --------------------------------------------------------------------------
# Other studies
# --------------------------------------------------------------------------

def test_inhaler_study_with_dates_labels_and_two_sensors(tmp_path):
    ds = load_dataset(write_inhaler_study(tmp_path), tmp_path)
    assert set(ds.device["name"]) == {"salbutamol"} and set(ds.report["daily_relief_inhaler"]) <= set(BANDS.values())
    assert ds.report.date.min() == 0 or ds.device.date.min() == 0
    # "None" is an answer worth 0, not a blank cell
    assert len(ds.report) == len(pd.read_csv(tmp_path / "diary.csv", keep_default_na=False)) and (ds.report["daily_relief_inhaler"] == 0).sum() > 20
    assert not any("blank" in n for n in ds.notes)
    r = run_dataset(ds, n_perm=1000)
    assert r.person.tolist() == [f"P-{p:03d}" for p in range(8)]        # study ids come back
    exact, unrelated = r[::2], r[1::2]
    assert (exact.p_bonferroni < 0.05).all() and (unrelated.status == NOT_CONCORDANT).all()
    # everyone who reports exactly what the device logged is found. The previous primary missed some of them: it
    # averaged in windows that skip the past 24 hours and threw away the window that matched perfectly.
    assert (exact.status == CONCORDANT).all()
    assert exact.observed_z.min() > unrelated.observed_z.max() + 0.3
    assert (r.n_configs > 0).all() and (r.block_length == 7).any()


def test_sleep_study_in_mixed_units_with_two_arms(tmp_path):
    ds = load_dataset(write_sleep_study(tmp_path), tmp_path)
    assert ds.device["value"].between(0, 16).all()                       # minutes became hours
    assert ds.group_names() == ["control", "feedback"]
    r = run_dataset(ds, n_perm=1000)
    accurate = r.person.astype(int) % 2 == 1
    assert (r.status[accurate] == CONCORDANT).all() and not (r.status[~accurate] == CONCORDANT).any()
    assert (r.n_patients_bonferroni == 6).all() and (r.n_configs == 2).all()  # arms are corrected separately
    assert (r.n_used <= r.n_answers).all() and (r.block_length == 4).all()    # only nights with both records
    d = describe(r).set_index("group")
    assert d.loc["control", "concordant"] == 3 and d.loc["control", "share_low"] < 0.5 < d.loc["control", "share_high"]


def test_sensitivity_scores(tmp_path):
    assert SCORES == {"main": PRIMARY, "wide": WIDE_SPEC, "mean": MEAN_SPEC}
    inhaler = load_dataset(write_inhaler_study(tmp_path, n_people=4), tmp_path)
    main, wide, mean = (run_dataset(inhaler, n_perm=500, score=k) for k in SCORES)
    pd.testing.assert_frame_equal(main, run_dataset(inhaler, n_perm=500))         # main is the default
    assert (wide.n_configs > main.n_configs).all() and (wide.observed_z != main.observed_z).all()
    # exact reporters have perfect windows: the median counts them, the mean leaves them out
    assert (mean.n_configs + mean.n_perfect == main.n_configs).all() and (mean.n_perfect[::2] > 0).all()
    with pytest.raises(ValueError, match="score must be one of"):
        run_dataset(inhaler, score="best")


def test_mean_score_for_a_paired_study(tmp_path):
    s = replace(write_sleep_study(tmp_path, n_people=4), round_to=(0, 0.5, 1))    # with two readings mean and median are equal
    q, f = pd.read_csv(tmp_path / "diary.csv"), pd.read_csv(tmp_path / "fitbit.csv")
    f["tst_min"] = np.where(f.id == 1, f.id * 300 + f.night, f.tst_min)           # person 1: diary = device, every night
    q = q.merge(f, on=["id", "night"], how="left")
    q["tst_diary"] = np.where((q.id == 1) & q.tst_min.notna(), q.tst_min / 60, q.tst_diary)
    q.drop(columns="tst_min").to_csv(tmp_path / "diary.csv", index=False)
    f.to_csv(tmp_path / "fitbit.csv", index=False)
    ds = load_dataset(s, tmp_path)
    main, mean = (run_dataset(ds, n_perm=1000, score=k).set_index("person") for k in ("main", "mean"))
    assert main.loc["1", "status"] == CONCORDANT and main.loc["1", "n_perfect"] == 3
    # an honest limit of the mean: with nothing but perfect matches there is no number to average
    assert mean.loc["1", "status"] == NOT_ASSESSABLE and "matches perfectly" in mean.loc["1", "reason"]
    assert mean.loc["3", "observed_z"] != main.loc["3", "observed_z"]
    with pytest.raises(ValueError, match="no wider ones"):
        run_dataset(ds, score="wide")


def test_workers_do_not_change_results(tmp_path):
    ds = load_dataset(write_sleep_study(tmp_path, n_people=4), tmp_path)
    pd.testing.assert_frame_equal(run_dataset(ds, n_perm=500), run_dataset(ds, n_perm=500, workers=2))


def test_short_and_constant_records_are_not_assessable(tmp_path):
    s = write_sleep_study(tmp_path, n_people=4)
    q, f = pd.read_csv(tmp_path / "diary.csv"), pd.read_csv(tmp_path / "fitbit.csv")
    q = q[(q.id != 1) | (q.night <= 6)]
    q.loc[q.id == 2, "tst_diary"] = 7.0
    q.to_csv(tmp_path / "diary.csv", index=False)
    r = run_dataset(load_dataset(s, tmp_path), n_perm=1000).set_index("person")
    assert r.loc["1", "status"] == r.loc["2", "status"] == NOT_ASSESSABLE
    assert "too few" in r.loc["1", "reason"] and "never vary" in r.loc["2", "reason"]
    assert r.loc["1", "n_patients_bonferroni"] == 1                      # the constant record is not counted


def test_permutations_grow_with_the_cohort(tmp_path):
    assert permutations_needed(15) == 10_000 and permutations_needed(250) == 25_000
    ds = load_dataset(write_sleep_study(tmp_path), tmp_path)
    with pytest.raises(ValueError, match="cannot give a significant result"):
        run_dataset(ds, n_perm=60)
    with pytest.raises(ValueError, match="block-permutation"):
        run_dataset(ds, world="span=union__case=A")
    with pytest.raises(ValueError, match="paired dataset has none"):
        run_dataset(ds, world="span=union__case=C__null=block")


# --------------------------------------------------------------------------
# Problems are reported, not guessed around
# --------------------------------------------------------------------------

def _break(tmp_path, change):
    s = write_sleep_study(tmp_path, n_people=4)
    q, f = pd.read_csv(tmp_path / "diary.csv"), pd.read_csv(tmp_path / "fitbit.csv")
    q, f = change(q, f)
    q.to_csv(tmp_path / "diary.csv", index=False)
    f.to_csv(tmp_path / "fitbit.csv", index=False)
    return s


@pytest.mark.parametrize("change,message", [
    (lambda q, f: (q.rename(columns={"tst_diary": "tst"}), f), "no column"),
    (lambda q, f: (q, pd.concat([f, f.iloc[:1]])), "share a person and a day"),
    (lambda q, f: (q.assign(tst_diary=q.tst_diary.astype(str) + "h"), f), "are not numbers"),
    (lambda q, f: (q, f.assign(night="2025-01-05")), "cannot be lined up"),
    (lambda q, f: (q.assign(arm=["x", "y"] * (len(q) // 2) + ["x"] * (len(q) % 2)), f), "more than one group"),
    (lambda q, f: (q.assign(arm="other"), f), "primary_group"),
    (lambda q, f: (q, f.assign(id=f.id + 100)), "nobody has both"),
])
def test_unusable_files_are_explained(tmp_path, change, message):
    with pytest.raises(DatasetError, match=message):
        load_dataset(_break(tmp_path, change), tmp_path)


def test_unknown_answer_labels_are_listed(tmp_path):
    s = write_inhaler_study(tmp_path, n_people=2, days=10)
    q = pd.read_csv(tmp_path / "diary.csv", keep_default_na=False)
    q.loc[0, "rescue"] = "not sure"
    q.to_csv(tmp_path / "diary.csv", index=False)
    with pytest.raises(DatasetError, match="not sure"):
        load_dataset(s, tmp_path)


def test_long_nights_are_kept_unless_a_study_sets_a_range(tmp_path):
    s = _break(tmp_path, lambda q, f: (q.assign(tst_diary=q.tst_diary.where(q.index != 0, 40)), f[f.id != 4]))
    kept = load_dataset(s, tmp_path)
    assert kept.report["daily_relief_inhaler"].max() == 40 and not any("outside" in n for n in kept.notes)
    assert read_settings("pmdata").valid_range is None and read_settings("insomnia").valid_range is None
    notes = " | ".join(load_dataset(replace(s, valid_range=(0, 16)), tmp_path).notes)
    assert "1 reported values outside 0-16 hours" in notes and "1 people have answers but no device record" in notes


def test_templates_refuse_to_run_until_filled_in(tmp_path):
    for name in ("ipredict", "insomnia"):
        s = read_settings(name)
        assert s.unfinished
        with pytest.raises(DatasetError, match="need filling in"):
            load_dataset(s, tmp_path)
    assert read_settings("ipredict").kind == "events" and read_settings("insomnia").kind == "paired"
    assert {p.stem for p in SETTINGS_DIR.glob("*.toml")} == {"aamos00", "ipredict", "insomnia", "pmdata"}
    with pytest.raises(DatasetError, match="available"):
        read_settings("nope")


@pytest.mark.parametrize("k1, n1, k0, n0, expected", [
    (56, 70, 48, 80, (0.2000, 0.0524, 0.3339)),     # Newcombe (1998), Table II, method 10, examples a, c and h
    (6, 7, 2, 7, (0.5714, 0.0582, 0.8062)),
    (10, 10, 0, 10, (1.0, 0.6075, 1.0)),
])
def test_difference_between_groups_matches_the_published_examples(k1, n1, k0, n0, expected):
    table = pd.DataFrame({"group": ["control", "feedback"], "assessable": [n0, n1], "concordant": [k0, k1]})
    r = compare_groups(table, "control").iloc[0]
    assert (r.group, r.compared_with) == ("feedback", "control")
    np.testing.assert_allclose(r[["difference", "low", "high"]].astype(float), expected, atol=6e-5)


def test_difference_is_blank_when_a_group_has_nobody_to_assess():
    table = pd.DataFrame({"group": ["control", "feedback"], "assessable": [0, 5], "concordant": [0, 3]})
    assert compare_groups(table, "control")[["difference", "low", "high"]].isna().all(axis=None)


def write_uses_study(folder, n_people=6, days=90, seed=2):
    """People type how many times they used the inhaler; a use is one or two puffs, 45-64 s apart. Even-numbered people are exact."""
    g = np.random.default_rng(seed)
    q, dev = [], []
    for p in range(n_people):
        for d in range(1, days + 1):
            uses = int(g.poisson(1.5))
            for start in g.choice(np.arange(0, 126), uses, replace=False) * 600:          # at least 10 minutes apart, before 21:00
                for s in [start, start + 45 + int(g.integers(20))][:1 + (g.random() < 0.65)]:
                    dev.append((p, d, f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}", "salbutamol"))
            q.append((p, d, "22:00:00", uses if p % 2 == 0 else int(g.poisson(1.5))))
    pd.DataFrame(q, columns=["id", "day", "time", "times_used"]).to_csv(folder / "diary.csv", index=False)
    pd.DataFrame(dev, columns=["id", "day", "time", "drug"]).sample(frac=1, random_state=1).to_csv(folder / "sensor.csv", index=False)
    return DatasetSettings(
        name="made-up uses", kind="events", description="", unit="uses", typed_counts=True, use_gap_seconds=120,
        report=Columns("diary.csv", "id", day="day", time="time", value="times_used"),
        device=Columns("sensor.csv", "id", day="day", time="time", name="drug"))


def test_puffs_become_uses_and_typed_numbers_stay_numbers(tmp_path):
    s = write_uses_study(tmp_path)
    ds, puffs = load_dataset(s, tmp_path), load_dataset(replace(s, use_gap_seconds=None), tmp_path)
    # uses recovered from the puffs equal what exact people typed
    typed = ds.report[ds.report.user_key == 2].set_index("date")["daily_relief_inhaler"]
    used = ds.device[ds.device.user_key == 2].groupby("date").size().reindex(typed.index, fill_value=0)
    assert (typed == used).all() and len(puffs.device) > 1.4 * len(ds.device)
    assert any("count as the same use" in n for n in ds.notes)
    r, banded, every_puff = (run_dataset(d, n_perm=1000) for d in (ds, replace(ds, settings=replace(s, typed_counts=False)), puffs))
    assert (r.n_configs == 10).all()                                     # five windows, with and without days of two zeros
    assert (r.status[::2] == CONCORDANT).all() and (r.status[1::2] == NOT_CONCORDANT).all()
    assert (r.n_perfect[::2] >= 2).all()                                 # the 24 hours before the answer match exactly
    assert (r.observed_z[::2] > banded.observed_z[::2]).all()            # 1 and 2 are different answers, not one band
    assert (every_puff.n_perfect == 0).all()


def test_a_use_is_a_run_of_puffs_each_close_to_the_one_before(tmp_path):
    s = write_uses_study(tmp_path, n_people=2, days=5)
    times = ["23:59:00", "08:00:00", "08:01:30", "08:03:30", "08:05:31", "08:05:31"]
    pd.DataFrame({"id": 1, "day": [1, 2, 2, 2, 2, 2], "time": times, "drug": "a"}).to_csv(tmp_path / "sensor.csv", index=False)
    assert load_dataset(s, tmp_path).device["time"].tolist() == ["23:59:00", "08:00:00", "08:05:31"]
    pd.DataFrame({"id": 1, "day": [1, 2, 2], "time": ["23:59:00", "00:00:30", "00:01:00"], "drug": ["a", "a", "b"]}).to_csv(tmp_path / "sensor.csv", index=False)
    assert load_dataset(s, tmp_path).device["time"].tolist() == ["23:59:00", "00:01:00"]      # across midnight; another inhaler is another use


def test_typed_counts_cannot_be_mixed_with_labels_or_nights(tmp_path):
    with pytest.raises(DatasetError, match="either typed numbers"):
        replace(write_uses_study(tmp_path), top_answer=12)
    with pytest.raises(DatasetError, match="for events"):
        replace(write_sleep_study(tmp_path), typed_counts=True)
    s = read_settings("ipredict")
    assert s.typed_counts and s.use_gap_seconds == 120 and not read_settings("aamos00").typed_counts
