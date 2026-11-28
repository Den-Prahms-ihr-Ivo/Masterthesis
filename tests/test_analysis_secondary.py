"""Secondary and descriptive tables in analysis.py (exposé §4.3-4.7, Table A2).

Hand-built instance tables with values chosen so every mean and difference can be
checked by eye. None of these tables carries a verdict; the intervals use the same
seeded bootstrap as the hypotheses (constant data gives a zero-width interval, which
the tests use to pin exact values).
"""

import io
import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from repair import analysis
from repair.model import (
    AvailabilityRemoval,
    AvailabilityRestoration,
    DemandChange,
    PreferenceChange,
    SequenceProfile,
)

SF, QL, HWF, QO = analysis.SF, analysis.QL, analysis.HWF, analysis.QO


def _row(cell, arm, instance, size=40, profile="balanced", **values):
    row = {
        "cell": cell, "size_class": size, "profile": profile, "instance": instance, "arm": arm,
        **dict.fromkeys(analysis.METRICS, 0.0), "n_sequences": 1, "n_spearman": 0,
    }
    row.update(values)
    return row


def _cell(cell, n=3, size=40, profile="balanced", gap_sf=10.0, churn_ql=0.5, gini_hwf=0.3):
    """n instances; SF, QL, HWF, QO with constant differences across instances:
    SF - QL gap = gap_sf, QL - SF churn = churn_ql - 0.1, HWF - SF gini = gini_hwf - 0.5,
    HWF - SF total_burden = -2, HWF - SF sum_g = +1."""
    rows = []
    for i in range(n):
        common = float(i)  # instance level, cancels in every paired difference
        rows += [
            _row(cell, SF, i, size, profile, sum_g=gap_sf + common, sum_C=0.1 + common,
                 gini=0.5 + common, total_burden=10.0 + common, binding_rate=0.6),
            _row(cell, QL, i, size, profile, sum_g=0.0 + common, sum_C=churn_ql + common,
                 gini=0.4 + common, total_burden=20.0 + common, binding_rate=0.4),
            _row(cell, HWF, i, size, profile, sum_g=gap_sf + 1 + common, sum_C=0.1 + common,
                 gini=gini_hwf + common, total_burden=8.0 + common, binding_rate=0.6),
            _row(cell, QO, i, size, profile, sum_g=0.0 + common, sum_C=0.9 + common,
                 gini=0.35 + common, total_burden=30.0 + common, binding_rate=0.3),
        ]
    return rows


# --- arm_contrasts / robustness_contrasts ----------------------------------------------


def test_arm_contrasts_values_and_alongside_columns():
    inst = pd.DataFrame(_cell("robustness"))

    table = analysis.arm_contrasts(inst, "robustness").set_index("contrast")

    assert list(table.index) == ["sf_ql_gap", "ql_sf_churn", "hwf_sf_gini"]
    assert table.loc["sf_ql_gap", ["mean", "lower", "upper"]].tolist() == [10.0] * 3
    assert table.loc["ql_sf_churn", "mean"] == pytest.approx(0.4)
    assert table.loc["hwf_sf_gini", "mean"] == pytest.approx(-0.2)
    assert table.loc["hwf_sf_gini", "total_burden_diff"] == pytest.approx(-2.0)
    assert table.loc["hwf_sf_gini", "sum_g_diff"] == pytest.approx(1.0)
    assert math.isnan(table.loc["sf_ql_gap", "total_burden_diff"])
    assert (table["n"] == 3).all() and (table["cell"] == "robustness").all()


def test_arm_contrasts_only_uses_the_requested_cell():
    inst = pd.DataFrame(_cell("robustness", gap_sf=10.0) + _cell("main", gap_sf=99.0))

    table = analysis.arm_contrasts(inst, "robustness")

    assert table.loc[table["contrast"] == "sf_ql_gap", "mean"].item() == 10.0


def test_arm_contrasts_has_no_verdict_column():
    """Exposé §4.7: only H1-H3 are primary; everything here is secondary."""
    table = analysis.arm_contrasts(pd.DataFrame(_cell("undersupplied")), "undersupplied")
    assert "verdict" not in table.columns


def test_arm_contrasts_empty_cell_gives_headers_only():
    table = analysis.arm_contrasts(pd.DataFrame(_cell("main")), "robustness")
    assert table.empty and "contrast" in table.columns


def test_robustness_contrasts_sit_next_to_main_n40_balanced():
    """The reader must see whether a contrast holds when events do not target S0."""
    inst = pd.DataFrame(
        _cell("robustness", n=3, gap_sf=10.0)
        + _cell("main", n=4, gap_sf=12.0)
        + _cell("main", n=4, gap_sf=50.0, profile="preference")   # not the reference
        + _cell("main", n=4, gap_sf=70.0, size=20)                # not the reference
    )

    table = analysis.robustness_contrasts(inst).set_index("contrast")

    gap = table.loc["sf_ql_gap"]
    assert (gap["mean"], gap["n"]) == (10.0, 3)
    assert (gap["main_mean"], gap["main_lower"], gap["main_upper"], gap["main_n"]) == (12.0, 12.0, 12.0, 4)


# --- arm_summary --------------------------------------------------------------------------


def test_arm_summary_means_per_arm():
    inst = pd.DataFrame(_cell("undersupplied", n=3))

    table = analysis.arm_summary(inst, "undersupplied").set_index("arm")

    assert table.loc[SF, "sum_g"] == pytest.approx(10.0 + 1.0)   # mean of common 0, 1, 2 is 1
    assert table.loc[QO, "total_burden"] == pytest.approx(31.0)
    assert table.loc[QL, "binding_rate"] == pytest.approx(0.4)
    assert (table["n"] == 3).all()
    assert list(table.columns[-5:]) == list(analysis.ARM_OUTCOMES)


# --- sensitivity_grid ----------------------------------------------------------------------


def _grid():
    rows = _cell("main", n=3)
    for i in range(3):
        for arm, gini in (("WQS-chained-l1", 0.45), ("WQS-chained-l4", 0.49),
                          ("HWF-chained-a1/2", 0.4), ("HWF-chained-a2", 0.2)):
            rows.append(_row("main", arm, i, gini=gini + i, sum_g=5.0 + i))
    rows += _cell("main", n=3, size=20)           # another size class: ignored
    return pd.DataFrame(rows)


def test_sensitivity_grid_arm_order_and_paired_differences():
    table = analysis.sensitivity_grid(_grid())
    gini = table.loc[table["outcome"] == "gini"].set_index("arm")

    assert list(gini.index) == [
        SF, QL, QO, "WQS-chained-l1", "WQS-chained-l4",
        "HWF-chained-a1/2", HWF, "HWF-chained-a2",
    ]
    assert math.isnan(gini.loc[SF, "diff_mean"])          # SF is the reference
    assert gini.loc[SF, "arm_mean"] == pytest.approx(1.5)
    assert gini.loc["HWF-chained-a2", "diff_mean"] == pytest.approx(-0.3)
    assert gini.loc["HWF-chained-a1/2", "diff_mean"] == pytest.approx(-0.1)
    assert gini.loc["WQS-chained-l4", "diff_mean"] == pytest.approx(-0.01)
    assert (gini.loc[gini.index != SF, "n"] == 3).all()


def test_sensitivity_grid_only_main_n40_balanced():
    rows = _cell("main", n=2, profile="preference") + _cell("robustness", n=2)
    assert analysis.sensitivity_grid(pd.DataFrame(rows)).empty


@pytest.mark.parametrize("arms, expected", [
    (["HWF-chained-a2", "HWF-chained-a1/2", HWF], ["HWF-chained-a1/2", HWF, "HWF-chained-a2"]),
    (["WQS-chained-l4", "WQS-chained-l1", "WQS-chained-l2", QO, SF],
     [SF, QO, "WQS-chained-l1", "WQS-chained-l2", "WQS-chained-l4"]),
])
def test_arm_order(arms, expected):
    assert sorted(arms, key=analysis._arm_order) == expected


# --- binding_rates -------------------------------------------------------------------------


def test_binding_rates_per_arm_over_instances():
    rows = _cell("main", n=2)
    rows[0]["binding_rate"] = 0.8                 # SF, instance 0: SF mean (0.8 + 0.6) / 2
    table = analysis.binding_rates(pd.DataFrame(rows)).set_index("arm")

    assert table.loc[SF, "mean_binding_rate"] == pytest.approx(0.7)
    assert table.loc[QL, "mean_binding_rate"] == pytest.approx(0.4)
    assert (table["n"] == 2).all()


# --- acceptance ------------------------------------------------------------------------------

ACCEPTANCE_CSV = """size_class,under_supplied,index,base_seed,used_seed,draws,rejected,replaced,lambda_star_0,s0_certified
20,False,0,1,1,1,0,False,0,True
20,False,1,2,3,3,2,False,0,True
40,True,0,4,4,1,0,False,0,True
40,True,1,5,5,1,0,False,6,True
40,True,2,6,6,1,0,True,6,True
40,True,3,7,7,1,0,False,10,False
"""


def _acceptance():
    return pd.read_csv(io.StringIO(ACCEPTANCE_CSV))


def test_acceptance_summary_per_size_and_supply():
    table = analysis.acceptance_summary(_acceptance())
    main = table.loc[~table["under_supplied"]].iloc[0]
    under = table.loc[table["under_supplied"]].iloc[0]

    assert (main["n"], main["mean_draws"], main["max_draws"], main["rejected"]) == (2, 2.0, 3, 2)
    assert main["lambda0_positive_share"] == 0.0
    assert under["n"] == 4
    assert under["replaced_share"] == pytest.approx(0.25)
    assert under["s0_certified_share"] == pytest.approx(0.75)
    assert under["lambda0_positive_share"] == pytest.approx(0.75)
    assert (under["lambda0_min"], under["lambda0_median"], under["lambda0_max"]) == (0.0, 6.0, 10.0)


def test_acceptance_summary_accepts_string_booleans():
    """A CSV read without type hints may give "True"/"False" strings."""
    data = _acceptance().astype(str)
    table = analysis.acceptance_summary(data)
    assert table.loc[table["under_supplied"], "replaced_share"].item() == pytest.approx(0.25)


def test_lambda0_distribution_counts_and_shares_under_supplied_only():
    table = analysis.lambda0_distribution(_acceptance())

    assert table["lambda_star_0"].tolist() == [0.0, 6.0, 10.0]
    assert table["count"].tolist() == [1, 2, 1]
    assert table["share"].tolist() == pytest.approx([0.25, 0.5, 0.25])
    assert (table["size_class"] == 40).all()


def test_acceptance_tables_empty_without_acceptance_csv():
    assert analysis.acceptance_summary(pd.DataFrame()).empty
    assert analysis.lambda0_distribution(pd.DataFrame()).empty


# --- fallback_rates --------------------------------------------------------------------------


def _result(cell, size, profile, events):
    return SimpleNamespace(
        cell=cell,
        instance=SimpleNamespace(meta=SimpleNamespace(size_class=size)),
        sequence=SimpleNamespace(profile=profile, events=tuple(events)),
    )


def test_fallback_rates_per_event_type():
    results = [
        _result("main", 20, SequenceProfile.BALANCED, [
            DemandChange(shift=1, delta=1, fallback=True),
            DemandChange(shift=2, delta=-1),
            AvailabilityRemoval(pairs=((1, 0),), fallback=True),
            PreferenceChange(changes=((1, 0, 2),)),
        ]),
        _result("main", 20, SequenceProfile.BALANCED, [DemandChange(shift=3, delta=1)]),
        _result("rq2", 40, "rq2", [AvailabilityRestoration(volunteer=1, period=0)]),   # no flag: skipped
    ]

    table = analysis.fallback_rates(results).set_index("event")

    assert table.loc["DemandChange", ["n_events", "n_fallback"]].tolist() == [3, 1]
    assert table.loc["DemandChange", "fallback_share"] == pytest.approx(1 / 3)
    assert table.loc["AvailabilityRemoval", "fallback_share"] == 1.0
    assert table.loc["PreferenceChange", "n_fallback"] == 0
    assert "AvailabilityRestoration" not in table.index
    assert (table["profile"] == "balanced").all()


# --- rq2_exploratory ---------------------------------------------------------------------------


def _rq2_row(instance, sequence, d_pre, delta, p, lock_in, eligible=True, size=20):
    return {
        "cell": "rq2", "size_class": size, "instance": instance, "sequence": sequence,
        "prefix": 15, "eligible_primary": eligible, "D": 1.0, "D_pre": d_pre, "P": p,
        "lock_in": lock_in, "delta_u_6": delta, "U_anchored": 10.0, "U_chained": 9.0,
    }


def test_rq2_exploratory_averages_within_instance_and_skips_ineligible():
    rq2 = pd.DataFrame([
        _rq2_row(0, 0, d_pre=2.0, delta=1.0, p=1.0, lock_in=True),
        _rq2_row(0, 1, d_pre=4.0, delta=3.0, p=0.5, lock_in=False),   # instance 0: D_pre 3
        _rq2_row(1, 0, d_pre=3.0, delta=2.0, p=np.nan, lock_in=True),  # P undefined
        _rq2_row(2, 0, d_pre=99.0, delta=99.0, p=0.0, lock_in=True, eligible=False),
    ])

    row = analysis.rq2_exploratory(rq2).iloc[0]

    assert row["n"] == 2
    assert (row["d_pre_mean"], row["d_pre_lower"], row["d_pre_upper"]) == (3.0, 3.0, 3.0)
    assert row["delta_u_6_mean"] == pytest.approx(2.0)
    assert row["p_mean"] == pytest.approx(0.75)
    assert (row["n_p_defined"], row["n_p_undefined"]) == (1, 1)
    assert row["lock_in_count"] == 2 and row["lock_in_share"] == pytest.approx(2 / 3)


def test_rq2_exploratory_reads_lock_in_strings_from_csv():
    rq2 = pd.DataFrame([
        _rq2_row(0, 0, 0.0, 0.0, 1.0, "True"),
        _rq2_row(1, 0, 0.0, 0.0, 1.0, "False"),
    ])
    assert analysis.rq2_exploratory(rq2).iloc[0]["lock_in_count"] == 1
