"""scripts/figures.py: every figure is drawn from analyse.py's CSV tables alone.

Uses small hand-made tables in tmp_path (no result files, no solver). Skipped when
matplotlib is not installed (it is an optional extra: uv sync --extra figures).
"""

import pandas as pd
import pytest

pytest.importorskip("matplotlib")

from scripts import figures  # noqa: E402

SIZES = (20, 40)
PROFILES = ("availability", "balanced", "preference")


def _tables(folder):
    folder.mkdir()
    ci = {"mean": 1.0, "lower": 0.5, "upper": 1.5, "n": 10}
    pd.DataFrame([
        {"size_class": s, "component": c, **ci, "verdict": "supported"}
        for s in SIZES for c in ("gap", "churn", "joint")
    ]).to_csv(folder / "h1.csv", index=False)
    pd.DataFrame([
        {"size_class": s, "profile": p, **ci, "verdict": "supported",
         "total_burden_diff": 0.1, "sum_g_diff": 2.0}
        for s in SIZES for p in PROFILES
    ]).to_csv(folder / "h2.csv", index=False)
    pd.DataFrame([{"size_class": s, **ci, "verdict": "supported"} for s in SIZES]).to_csv(
        folder / "h3.csv", index=False)
    pd.DataFrame([
        {"cell": "main", "size_class": 40, "instance": i, "profile": p, "sequence": 0,
         "arm": arm, "t": t, "U": 1.0, "g": float(t), "C": 0.1, "B": 0.0, "A": 0,
         "certified": True, "classification": "binding"}
        for i in range(2) for p in PROFILES for arm in figures.ARM_COLOURS for t in range(1, 16)
    ]).to_csv(folder / "step_table.csv", index=False)
    arms = ["SF-chained", "QL-chained", "QO", "WQS-chained-l1", "WQS-chained-l2",
            "WQS-chained-l4", "HWF-chained-a1/2", "HWF-chained-a1", "HWF-chained-a2"]
    pd.DataFrame([
        {"arm": a, "outcome": o, "arm_mean": 1.0, "diff_mean": -0.1, "lower": -0.2,
         "upper": 0.0, "n": 10}
        for a in arms for o in ("sum_g", "sum_C", "gini", "total_burden", "binding_rate")
    ]).to_csv(folder / "sensitivity.csv", index=False)
    return folder


def test_writes_every_figure_as_pdf_and_png(tmp_path):
    written = figures.write_figures(_tables(tmp_path / "analysis"), tmp_path / "figures")

    assert [p.name for p in written] == [
        f"{name}.{suffix}" for name in figures.FIGURES for suffix in ("pdf", "png")
    ]
    assert all(p.stat().st_size > 1000 for p in written)


def test_main_prints_the_written_paths(tmp_path, capsys):
    tables = _tables(tmp_path / "analysis")

    assert figures.main([str(tables), "--out", str(tmp_path / "figures")]) == 0
    assert capsys.readouterr().out.count(".pdf") == len(figures.FIGURES)


def test_setting_parses_fractions():
    assert figures._setting("HWF-chained-a1/2", "HWF-chained-a") == 0.5
    assert figures._setting("WQS-chained-l4", "WQS-chained-l") == 4.0
