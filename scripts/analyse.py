"""Create the analysis CSV tables from stored experiment results.

Run from the project root, with src on the import path:
    python scripts/analyse.py results/main --out results/main/analysis

I use the saved schedules to calculate the tables again, without calling
the solver. TABLES below lists the output files. Empty tables still get
their headers. The acceptance tables read acceptance.csv in the results folder
(written by make_instances.py); without it they stay empty. Figures come from
scripts/figures.py, which reads only these CSV files.
"""

import csv
import argparse

import pandas as pd

from fractions import Fraction
from pathlib import Path

from repair import analysis, metrics, storage

# file name -> what it holds; write_tables writes exactly these (CSV, one header row)
TABLES = {
    "step_table.csv": "metrics.step_rows over every RQ1 / robustness / undersupplied result",
    "sequence_table.csv": "analysis.sequence_table",
    "instance_table.csv": "analysis.instance_table (primary)",
    "instance_table_all.csv": "analysis.instance_table(primary=False), the secondary analysis",
    "rq2_table.csv": "analysis.rq2_table",
    "h1.csv": "analysis.evaluate_h1",
    "h2.csv": "analysis.evaluate_h2",
    "h3.csv": "analysis.evaluate_h3",
    "burden_agreement.csv": "analysis.burden_sensitivity()['agreement']",
    "burden_h2_cells.csv": "analysis.burden_sensitivity()['h2_cells']",
    # secondary and descriptive tables (no verdicts; exposé §4.3-4.7, Table A2)
    "robustness.csv": "analysis.robustness_contrasts: robustness cell next to main n = 40",
    "undersupplied_contrasts.csv": "analysis.arm_contrasts for the under-supplied cell",
    "undersupplied_arms.csv": "analysis.arm_summary for the under-supplied cell",
    "sensitivity.csv": "analysis.sensitivity_grid: every arm of main n = 40 balanced vs SF",
    "binding_rates.csv": "analysis.binding_rates per cell, size, profile and arm",
    "acceptance_summary.csv": "analysis.acceptance_summary of acceptance.csv",
    "lambda0_distribution.csv": "analysis.lambda0_distribution (under-supplied class)",
    "fallback.csv": "analysis.fallback_rates over all stored events",
    "rq2_exploratory.csv": "analysis.rq2_exploratory: D_pre, persistence, lock-in share",
}


def write_tables(results: Path, out: Path) -> list[Path]:
    """Read the stored results once and write the tables listed in TABLES.

    Calculate all tables before writing them, so a calculation error does not
    leave a partially updated set. Create the output directory if needed and
    return the written paths in TABLES order.
    """
    stored = list(storage.read_results(results))

    # Per-sequence metrics feed both primary and secondary instance summaries.
    sequences = analysis.sequence_table(stored)
    instances = analysis.instance_table(sequences)
    instances_all = analysis.instance_table(sequences, primary=False)
    rq2 = analysis.rq2_table(stored)

    sensitivity = analysis.burden_sensitivity(instances)

    acceptance_path = results / "acceptance.csv"
    acceptance = (
        pd.read_csv(acceptance_path) if acceptance_path.exists() else pd.DataFrame()
    )

    # Compute everything before writing, so a calculation failure does not
    # leave a mixture of newly generated and old tables.
    tables = {
        "sequence_table.csv": sequences,
        "instance_table.csv": instances,
        "instance_table_all.csv": instances_all,
        "rq2_table.csv": rq2,
        "h1.csv": analysis.evaluate_h1(instances),
        "h2.csv": analysis.evaluate_h2(instances),
        "h3.csv": analysis.evaluate_h3(rq2),
        "burden_agreement.csv": sensitivity["agreement"],
        "burden_h2_cells.csv": sensitivity["h2_cells"],
        "robustness.csv": analysis.robustness_contrasts(instances),
        "undersupplied_contrasts.csv": analysis.arm_contrasts(instances, "undersupplied"),
        "undersupplied_arms.csv": analysis.arm_summary(instances, "undersupplied"),
        "sensitivity.csv": analysis.sensitivity_grid(instances),
        "binding_rates.csv": analysis.binding_rates(instances),
        "acceptance_summary.csv": analysis.acceptance_summary(acceptance),
        "lambda0_distribution.csv": analysis.lambda0_distribution(acceptance),
        "fallback.csv": analysis.fallback_rates(stored),
        "rq2_exploratory.csv": analysis.rq2_exploratory(rq2),
    }

    step_columns = (
        "cell",
        "size_class",
        "instance",
        "under_supplied",
        "profile",
        "sequence",
        *metrics.STEP_KEYS,
    )

    step_rows = []
    for result in stored:
        if result.cell == "rq2":
            continue

        profile = result.sequence.profile
        identifiers = {
            "cell": result.cell,
            "size_class": result.instance.meta.size_class,
            "instance": result.instance.meta.seed,
            "under_supplied": result.instance.meta.under_supplied,
            "profile": getattr(profile, "value", profile),
            "sequence": result.sequence.seed,
        }

        for row in metrics.step_rows(result):
            step_rows.append(
                {
                    **identifiers,
                    **{
                        key: float(value) if isinstance(value, Fraction) else value
                        for key, value in row.items()
                    },
                }
            )

    out.mkdir(parents=True, exist_ok=True)
    written = []

    for filename in TABLES:
        path = out / filename

        if filename == "step_table.csv":
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=step_columns)
                writer.writeheader()
                writer.writerows(step_rows)
        else:
            tables[filename].to_csv(
                path,
                index=False,
                encoding="utf-8",
                na_rep="",
            )

        written.append(path)

    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    write_tables(args.results, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
