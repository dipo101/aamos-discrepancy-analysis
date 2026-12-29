"""The rolling-correlation figure: a window that cannot be scored is a gap, not a zero."""

from __future__ import annotations

import numpy as np
import pandas as pd

from temporal_correlation_analysis_v2 import compute_weighted_group_summary, get_group_rolling_correlations


def _days(key, device, answers):
    return pd.DataFrame({"user_key": key, "date_numeric": range(len(device)), "inhaler_usage": device, "daily_relief_inhaler": answers})


def test_windows_that_never_change_have_no_score():
    puffs = [1, 3, 5, 1, 3, 5] * 6
    df = pd.concat([_days(1, puffs + [0] * 36, puffs + [0] * 36), _days(2, puffs * 2, puffs[::-1] * 2)])
    r = get_group_rolling_correlations(df, [1, 2], 30)
    one = r[r.user_key == 1].set_index("date")
    assert np.isclose(one.correlation[29], 1) and one.fisher_z[60] > 0      # a few changing days are enough
    assert one.loc[70, ["correlation", "fisher_z", "p_value"]].isna().all()  # nothing changed in days 41-70
    # the group mean on that day is the other person's score, not an average with a zero
    s = compute_weighted_group_summary(r).set_index("date")
    assert s.n_patients[29] == 2 and s.n_patients[70] == 1
    assert np.isclose(s.weighted_mean_z[70], r[(r.user_key == 2) & (r.date == 70)].fisher_z.item())
    # with nobody to score the date stays, empty, so the line breaks
    alone = compute_weighted_group_summary(r[r.user_key == 1]).set_index("date")
    assert alone.n_patients[70] == 0 and np.isnan(alone.weighted_mean_z[70])
