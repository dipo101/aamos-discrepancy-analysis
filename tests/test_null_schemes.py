"""Block-permutation null: valid arrangements, validity under autocorrelation, and no change to the shuffle path."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import rankdata

from aamos_concordance.engine import run_patient_blocks, run_patient_sampled, sampled_permutations
from aamos_concordance.null_schemes import BLOCK_LENGTHS, attainable_p, block_length_for, block_permutations
from aamos_concordance.pipeline import generate_world_null, observed_per_config_table
from aamos_concordance.sensitivity import load_world_summaries
from aamos_concordance.summary import PREVIOUS_PRIMARY, PRIMARY, concordant_set, select
from aamos_concordance.worlds import (
    BASELINE, PRIMARY_WORLD, V2_DIR, WorldSpec, all_world_specs, list_worlds, null_scheme_world_specs, read_world_config, world_dir,
)
from tests.synthetic import make_dataset


@pytest.mark.parametrize("n,length", [(1, 7), (6, 7), (7, 7), (20, 7), (30, 4), (30, 1)])
def test_every_row_is_a_permutation(n, length):
    P = block_permutations(np.arange(n), length, 42, range(50))
    assert P.shape == (50, n)
    assert (np.sort(P, axis=1) == np.arange(n)).all()


def test_neighbours_stay_together_inside_blocks():
    n, length = 70, 7
    P = block_permutations(np.arange(n), length, 1, range(200))
    follows = ((P[:, 1:] - P[:, :-1]) % n == 1).mean()
    assert follows >= (length - 1) * (n // length) / (n - 1) - 1e-12   # only block joins can break a pair
    shuffled = sampled_permutations(n, 1, range(200))
    assert ((shuffled[:, 1:] - shuffled[:, :-1]) % n == 1).mean() < 0.05


def test_blocks_follow_time_order_not_row_order():
    order = np.array([3, 0, 4, 1, 5, 2])                     # row 3 is earliest
    P = block_permutations(order, 3, 0, range(300))
    in_time = P[:, order]                                    # source row for each chronological slot
    rank = np.empty(6, int); rank[order] = np.arange(6)
    steps = (rank[in_time[:, 1:]] - rank[in_time[:, :-1]]) % 6
    assert (steps[:, [0, 1, 3, 4]] == 1).all()               # inside both blocks, consecutive in time
    with pytest.raises(ValueError):
        block_permutations([0, 0, 1], 2, 0, [0])
    with pytest.raises(ValueError):
        block_permutations([0, 1], 0, 0, [0])


def test_result_does_not_depend_on_chunking():
    whole = block_permutations(np.arange(40), 7, 42, range(20))
    assert np.array_equal(whole, np.vstack([block_permutations(np.arange(40), 7, 42, r) for r in (range(0, 6), range(6, 20))]))


def test_attainable_p_exposes_short_records():
    few = block_permutations(np.arange(9), 7, 0, range(2000))
    many = block_permutations(np.arange(120), 7, 0, range(2000))
    assert attainable_p(np.arange(9.0), few) > 0.04          # two blocks: about 1 in 18
    assert attainable_p(np.arange(120.0), many) == pytest.approx(1 / 2001)


def _false_positive_rates(phi, n=80, reps=250, K=299):
    g = np.random.default_rng(7)
    hits = np.zeros(2)
    for _ in range(reps):
        x = np.zeros((2, n))
        x[:, 0] = g.standard_normal(2)
        for i in range(1, n):
            x[:, i] = phi * x[:, i - 1] + np.sqrt(1 - phi ** 2) * g.standard_normal(2)
        a, b = (rankdata(v) - (n + 1) / 2 for v in x)
        seed = int(g.integers(1 << 30))
        for j, P in enumerate((np.argsort(g.random((K, n)), axis=1), block_permutations(np.arange(n), 7, seed, range(K)))):
            z = b[P] @ a
            c = z.mean()
            hits[j] += (np.sum(np.abs(z - c) >= abs(a @ b - c)) + 1) / (K + 1) < 0.05
    return hits / reps


def test_blocks_control_false_positives_where_the_shuffle_does_not():
    shuffle, block = _false_positive_rates(0.7)
    assert shuffle > 0.15        # independent but drifting signals: three or more times the nominal 5 %
    assert block < 0.11 and block < shuffle / 2
    shuffle0, block0 = _false_positive_rates(0.0)
    assert block0 < 0.09 and shuffle0 < 0.09


def test_block_world_changes_only_the_null():
    q, inh = make_dataset(3)
    pid = int(q.user_key.value_counts().idxmax())
    base, block = WorldSpec("union", "A"), WorldSpec("union", "A", null_scheme="block7")
    pd.testing.assert_frame_equal(observed_per_config_table(base, q, inh, [pid]), observed_per_config_table(block, q, inh, [pid]))
    null, modes = generate_world_null(block, q, inh, [pid], n_perm=60)
    assert modes[pid]["mode"] == "sampled" and modes[pid]["block_length"] == 7 and 0 < modes[pid]["attainable_p"] <= 1
    # same table as calling the engine directly, whatever row order the questionnaire arrives in
    qq, ii = q[q.user_key == pid], inh[inh.user_key == pid]
    direct, _ = run_patient_blocks(pid, qq, ii, 0, 60, 42, 7, chunk=17)
    pd.testing.assert_frame_equal(null.reset_index(drop=True), direct)
    assert not np.allclose(direct["spearman_z"], run_patient_sampled(pid, qq, ii, 0, 60, 42)["spearman_z"], equal_nan=True)


def test_world_ids_and_grid_are_unchanged_by_the_new_axis():
    w = WorldSpec("Q", "B", 4, "chain60", "block7")
    assert w.world_id == "span=Q__case=B__k=04__dup=chain60__null=block7" and WorldSpec.parse(w.world_id) == w
    assert BASELINE.null_scheme == "shuffle" and "null_scheme" not in BASELINE.to_dict() and w.to_dict()["null_scheme"] == "block7"
    for bad in ("span=Q__case=A__null=shuffle", "span=Q__case=A__null=block5"):
        with pytest.raises(ValueError):
            WorldSpec.parse(bad)
    for scheme in ("block", "shuffle"):
        grid = all_world_specs(null_scheme=scheme)
        assert len(grid) == 336 and {x.null_scheme for x in grid} == {scheme}
    extra = null_scheme_world_specs()
    assert len(extra) == len(set(extra)) == 22 and {x.null_scheme for x in extra} == set(BLOCK_LENGTHS)


def test_length_rule():
    assert [block_length_for("block", n) for n in (9, 29, 55, 56, 173)] == [4, 4, 4, 7, 7]
    assert block_length_for("shuffle", 100) is None and block_length_for("block14", 9) == 14


def test_the_rule_can_detect_agreement_in_a_29_answer_record_and_fixed_7_cannot():
    n, m = 29, 56                                            # the insomnia trial's control arm
    floor = {length: m * attainable_p(np.arange(float(n)), block_permutations(np.arange(n), length, 0, range(10000))) for length in (4, 7)}
    assert floor[4] < 0.05 < floor[7]


def test_shuffle_grid_is_kept_apart():
    loaded = load_world_summaries(null_scheme="shuffle")
    assert len(loaded) == 336 and not any("__null=" in k for k in loaded)
    assert set(loaded) <= set(list_worlds())


def test_main_world_uses_the_rule_and_marks_who_can_be_assessed():
    d = world_dir(PRIMARY_WORLD)
    modes = read_world_config(PRIMARY_WORLD)["null_modes"]
    assert all(m["block_length"] == block_length_for("block", m["n_rows"]) for m in modes.values())
    summary = pd.read_csv(d / "summary.csv")
    s = select(summary, PREVIOUS_PRIMARY).set_index("patient_id")   # the spec both worlds were summarised with
    shuffled = select(pd.read_csv(world_dir(BASELINE) / "summary.csv"), PREVIOUS_PRIMARY).set_index("patient_id")
    assert sorted(s.index[~s.assessable]) == [328, 398, 454, 917]
    assert concordant_set(summary, PREVIOUS_PRIMARY) == [190, 702] and concordant_set(summary, PRIMARY) == [190, 294, 473, 702]
    assert np.allclose(s["observed_z"], shuffled.loc[s.index, "observed_z"], atol=1e-12)  # only the test changed


def test_identical_configurations_are_evaluated_once_without_changing_the_result(monkeypatch):
    from aamos_concordance import engine
    q, inh = make_dataset(3)
    pid = int(q.user_key.value_counts().idxmax())
    tables = engine.precompute_patient(pid, q[q.user_key == pid], inh[inh.user_key == pid], world="span=union__case=C")
    P = sampled_permutations(tables.n_rows, 0, range(5))
    calls = []
    real = engine.evaluate_config
    monkeypatch.setattr(engine, "evaluate_config", lambda *a: calls.append(1) or real(*a))
    out = engine.run_patient(tables, P, range(5)).set_index(["config_idx", "permutation_idx"])["spearman_z"]
    assert len(calls) <= 66                                  # the inert zero filter doubles every configuration
    for ci in (0, 40, 131):
        assert np.array_equal(out.loc[ci].to_numpy(), real(*tables.per_config[ci][:3], P, tables.per_config[ci][3])["spearman"], equal_nan=True)


def test_committed_block_null_headline():
    n = pd.read_csv(V2_DIR / "sensitivity" / "null_schemes.csv")
    sets = {k: (g[g.concordant_shuffle].patient_id.tolist(), g[g.concordant_block].patient_id.tolist())
            for k, g in n.groupby(["null_scheme", "world_id"])}
    for scheme in BLOCK_LENGTHS:                            # the length does not matter on the baseline span
        assert sets[(scheme, "span=union__case=A")] == ([190, 702, 917], [190, 702])
        assert sets[(scheme, "span=union__case=C")] == ([294, 473, 702], [294, 473, 702])
    for span in ("Q", "D", "intersection"):
        assert sets[("block7", f"span={span}__case=C")][1] == [294, 473, 702]
    base = n[(n.world_id == "span=union__case=A") & (n.null_scheme == "block7")].set_index("patient_id")
    assert sorted(base.index[~base.can_reach_significance]) == [328, 398, 454, 917]   # too few answers to judge
    # 190 keeps only 19 answers under D and intersection. Its Z does not fall, but the evidence is too thin:
    # blocks of 7 cannot reach significance at all; the rule's blocks of 4 barely can, and it does not pass.
    d = n[(n.world_id == "span=D__case=A") & (n.patient_id == 190)].set_index("null_scheme")
    assert (d.observed_z > 0.5).all() and not d.concordant_block.any()
    assert not d.can_reach_significance["block7"] and d.can_reach_significance["block"]
    assert d.p_bonferroni_block["block"] == pytest.approx(0.175, abs=0.001)
    # no deciding A or C call rests on Monte Carlo error
    fixed = n[n.null_scheme != "block"]                      # the main grid has its own check below
    deciding = fixed[(fixed.observed_z >= 0.5) & ~fixed.world_id.str.contains("case=B") & fixed.can_reach_significance]
    assert (deciding.resampling_risk_block < 1e-3).all()


# --------------------------------------------------------------------------
# Committed grid of the main analysis
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def main_grid():
    return load_world_summaries()


def test_committed_main_grid_matches_recomputation(main_grid):
    from aamos_concordance.sensitivity import grid
    committed = pd.read_csv(V2_DIR / "sensitivity" / "grid.csv", keep_default_na=False)
    fresh = grid(main_grid)
    assert len(main_grid) == 336 and len(committed) == len(fresh)
    for col in fresh.columns:
        a, b = committed[col].astype(str).tolist(), fresh[col].astype(str).tolist()
        assert a == b, col


def test_committed_main_grid_headline():
    ws = pd.read_csv(V2_DIR / "sensitivity" / "world_stability.csv", keep_default_na=False).set_index("world_id")
    assert len(ws) == 84
    a, b, c = (ws[ws.absence_case == k] for k in "ABC")
    # A: the duplicate reading never matters; 190 has only 19 answers left under D and intersection
    assert set(a[a.span.isin(["union", "Q"])].concordant) == {"190 294 473 702"}
    assert set(a[a.span.isin(["D", "intersection"])].concordant) == {"294 473 702"}
    # C: the span never matters. Kept repeats bring in 447; merging puffs within 60 s loses 294 and 702
    by_reading = {k: set(g.concordant) for k, g in c.groupby("duplicates")}
    assert by_reading.pop("artefact") == by_reading.pop("anchor30") == by_reading.pop("chain30") == {"294 473 702"}
    assert by_reading.pop("real") == by_reading.pop("resolution") == {"294 447 473 702"}
    assert by_reading.pop("anchor60") == by_reading.pop("chain60") == {"473"} and not by_reading
    assert all("473" in x.split() for x in [*a.concordant, *c.concordant])   # 473 is concordant in every A and C world
    assert set(b.concordant) == {"", "702"}
    ss = pd.read_csv(V2_DIR / "sensitivity" / "spec_stability.csv", keep_default_na=False)
    main = ss[ss.world_id == PRIMARY_WORLD.world_id].set_index("spec")["concordant"].to_dict()
    four = "190 294 473 702"
    assert main == {
        "plausible/spearman/median/perfect=keep": four, "plausible_wide/spearman/median/perfect=keep": four,
        "plausible/spearman/mean": "190 473 702", "effective/spearman/median/perfect=keep": "190 294 702",
        "plausible/pearson/median/perfect=keep": four, "plausible/spearman/median/min_rows=5/perfect=keep": four,
        "plausible/spearman/median/min_rows=20/perfect=keep": four,
        "plausible/spearman/median/min_rows=37/perfect=keep": "190 294 343 473 702",
        "plausible/spearman/median/exclude=fostair/perfect=keep": four,
        "effective/spearman/mean": "190 702", "all/spearman/mean": "294 473 702"}


def test_main_grid_calls_do_not_rest_on_monte_carlo_error(main_grid):
    """Known exceptions, pinned: 190 in one case B imputation, and 447 under C on span Q with minute-level repeats kept."""
    unsettled = set()
    for wid, s in main_grid.items():
        stopped = s[s.sequential_stopped.astype(bool)]
        assert stopped.sequential_matches_full.astype(bool).all(), wid
        p = select(s, PRIMARY)
        p = p[(p.observed_z >= 0.5) & p.assessable.astype(bool) & (p.resampling_risk > 1e-3)]
        unsettled |= {(WorldSpec.parse(wid).absence_case, WorldSpec.parse(wid).imputation, int(x)) for x in p.patient_id}
    assert unsettled == {("B", 6, 190), ("C", None, 447)}
