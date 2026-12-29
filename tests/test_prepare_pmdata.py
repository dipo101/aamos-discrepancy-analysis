"""The night rules of scripts/prepare_pmdata.py, on made-up records."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_pmdata import SCORES, device_nights, report_nights  # noqa: E402


def _answers(rows):
    return pd.DataFrame([{**dict.fromkeys(SCORES, score), "effective_time_frame": at, "sleep_duration_h": h} for at, h, score in rows])


def test_answers_after_midnight_belong_to_the_day_before():
    got = report_nights(_answers([("2019-11-16T23:50:57.679Z", 7, 3), ("2019-11-17T11:19:21.342Z", 6, 3)]))  # 00:50 and 12:19 in Oslo
    assert got.values.tolist() == [["2019-11-16", 7], ["2019-11-17", 6]]


def test_blank_forms_are_dropped_and_the_first_answer_is_kept():
    got = report_nights(_answers([("2019-12-12T10:50:00.000Z", 5, 3), ("2019-12-12T06:25:00.000Z", 7, 3), ("2019-12-13T06:00:00.000Z", 0, 0)]))
    assert got.values.tolist() == [["2019-12-12", 7]]


def test_repeated_records_count_once_and_the_longest_main_sleep_is_the_night():
    rec = lambda i, asleep, main: {"logId": i, "dateOfSleep": "2019-11-02", "minutesAsleep": asleep, "timeInBed": asleep + 30, "mainSleep": main}  # noqa: E731
    got = device_nights([rec(1, 360, True), rec(1, 360, True), rec(2, 120, True), rec(3, 60, False)])
    assert got.values.tolist() == [["2019-11-02", 6.0, 6.5, 9.0]]
