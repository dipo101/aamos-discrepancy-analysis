"""The two planned checks: other people's devices, and scores without slow trends."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from aamos_concordance.checks import describe_mismatched, mismatch, mismatched_check, trend_check, without_trend
from aamos_concordance.dataset_run import CONCORDANT, run_dataset
from aamos_concordance.datasets import load_dataset, read_settings
from tests.test_datasets import write_sleep_study


def _with_shared_trend(ds):
    """Everyone's answers and device become unrelated from day to day, but both fall slowly over the record."""
    g = np.random.default_rng(5)
    for frame, col in ((ds.report, "daily_relief_inhaler"), (ds.device, "value")):
        frame[col] = 9 - 4 * frame.date / frame.date.max() + g.normal(0, 0.8, len(frame))
    return ds


def test_mismatch_lines_people_up_on_their_first_answers(tmp_path):
    ds = load_dataset(write_sleep_study(tmp_path, n_people=8), tmp_path)
    m = mismatch(ds, 1)
    assert (m.people.person != m.people.device_from).all()
    group = ds.people.set_index("person")["group"]
    assert (group[m.people.person].to_numpy() == group[m.people.device_from].to_numpy()).all()       # arms never mix
    a, b = m.people.iloc[0][["person", "device_from"]].astype(int)
    first = lambda k: ds.report[ds.report.user_key == k].date.min()  # noqa: E731
    got, src = m.device[m.device.user_key == a], ds.device[ds.device.user_key == b]
    assert got.value.tolist() == src.value.tolist()[:len(got)]
    assert got.date.iloc[0] - first(a) == src.date.iloc[0] - first(b)
    assert m.report.groupby("user_key").date.max().loc[a] <= ds.report[ds.report.user_key == b].date.max() + first(a) - first(b)


def test_other_peoples_devices_rarely_agree(tmp_path):
    ds = load_dataset(write_sleep_study(tmp_path, n_people=12), tmp_path)
    r = mismatched_check(ds, n_perm=500)
    assert len(r) == 2 * 6 * 5 and not r.duplicated(["user_key", "device_from"]).any()     # every pair in each arm, once
    # one of these 60 passes by chance; at the size of the insomnia trial it was 1 of 1,514
    assert describe_mismatched(r)["concordant"].sum() == (r.status == CONCORDANT).sum() <= 1
    pd.testing.assert_frame_equal(r, mismatched_check(ds, n_perm=500, workers=3))


def test_a_shared_trend_disappears_and_day_to_day_agreement_stays(tmp_path):
    s = write_sleep_study(tmp_path, n_people=8, nights=100)
    real, trend = trend_check(load_dataset(s, tmp_path), n_perm=500), trend_check(_with_shared_trend(load_dataset(s, tmp_path)), n_perm=500)
    accurate = real.person.astype(int) % 2 == 1
    assert (real.z_no_trend[accurate] > 0.8).all() and (real.p_no_trend_bonferroni[accurate] < 0.05).all()
    assert trend.observed_z.median() > 0.5 and trend.z_no_trend.abs().max() < 0.35
    assert (trend.p_no_trend_bonferroni > 0.05).all()


def test_running_mean_follows_time_order():
    order = np.array([2, 0, 1])
    assert without_trend(np.array([2.0, 3.0, 1.0]), order, window=3).tolist() == [0.0, 0.5, -0.5]


def test_aamos_trend_check(data_dir):
    ds = load_dataset(read_settings("aamos00"), data_dir)
    r = trend_check(ds, n_perm=1000, workers=4).set_index("user_key")
    main = run_dataset(ds, n_perm=500, workers=4).set_index("user_key")
    assert np.allclose(r.observed_z, main.observed_z, rtol=0, atol=1e-12)          # the same main score, computed separately
    assert r.z_no_trend[[190, 294, 473, 702]].round(2).tolist() == [0.26, 0.46, 0.49, 0.88]
    assert (r.p_no_trend_bonferroni[[190, 294, 473, 702]] < 0.05).all()
    # the one pair of strangers that passes: both used a lot in the first month, then little
    strangers = mismatch(ds, 12)
    assert strangers.people.set_index("user_key").device_from[939] == "701"
    assert abs(trend_check(strangers, n_perm=100, workers=4).set_index("user_key").z_no_trend[939]) < 0.05
