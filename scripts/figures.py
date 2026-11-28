"""Draw the thesis figures from the CSV tables written by analyse.py.

Run from the project root, with src on the import path:
    python scripts/figures.py results/main/analysis --out results/main/figures

Every figure reads only the CSV files in the analysis folder, never the result
files, so each plotted number is also in a table (the table view of the figure).
Each figure is written as PDF (vector, for the thesis) and PNG (for a quick look).

Needs matplotlib: uv sync --extra figures (or pip install matplotlib).

Figures:
    fig1_h1        H1 contrast (preference minus availability) per size class, gap and churn
    fig2_h2        H2: Gini(HWF) - Gini(SF) per size class and profile, plus total burden
    fig3_h3        H3: D per size class
    fig4_steps     mean g_t and C_t over the horizon per arm, main cell, one size class
    fig5_grid      sensitivity grid: WQS over lam and HWF over alpha, difference to SF

Design: one y-axis per panel (small multiples instead of dual axes), thin marks,
95 % intervals as error bars, a zero line where zero decides a verdict, colours
fixed per entity (an arm or profile always has the same colour), direct labels and
a legend, recessive grid. Colours are the validated reference palette (dataviz
skill): arms use categorical slots 1-5, profiles slots 6-8 (all-pairs valid);
marker shapes repeat the profile identity for colour-blind and grey-scale readers.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ARM_COLOURS = {
    "SF-chained": "#257de0",       # slot 1 blue
    "QL-chained": "#f47230",       # slot 2 orange
    "QO": "#00b894",               # slot 3 aqua
    "WQS-chained-l2": "#f2a600",   # slot 4 yellow
    "HWF-chained-a1": "#ee7fac",   # slot 5 magenta
}
ARM_LABELS = {
    "SF-chained": "SF", "QL-chained": "QL", "QO": "QO",
    "WQS-chained-l2": "WQS (λ = 2)", "HWF-chained-a1": "HWF (α = 1)",
}
PROFILE_STYLE = {                  # colour, marker
    "balanced": ("#008a17", "o"),       # slot 6 green
    "availability": ("#6a4ce2", "s"),   # slot 7 violet
    "preference": ("#ec4647", "^"),     # slot 8 red
}
SINGLE = "#257de0"                 # one-series figures
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e7e7e7"

FIGURES = ("fig1_h1", "fig2_h2", "fig3_h3", "fig4_steps", "fig5_grid")


def _style(plt) -> None:
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "text.color": TEXT, "axes.labelcolor": TEXT, "axes.edgecolor": TEXT_2,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "lines.linewidth": 2, "savefig.dpi": 200,
        "figure.facecolor": "white", "axes.facecolor": "white",
    })


def _zero(ax) -> None:
    ax.axhline(0, color=TEXT_2, linewidth=0.8, zorder=1)


def _interval(ax, x, row, colour, marker="o", label=None) -> None:
    """Point at the mean with a 95 % interval bar (mean, lower, upper columns)."""
    ax.errorbar(
        [x], [row["mean"]],
        yerr=[[row["mean"] - row["lower"]], [row["upper"] - row["mean"]]],
        fmt=marker, color=colour, markersize=6, elinewidth=1.5, capsize=3,
        markeredgecolor="white", markeredgewidth=1, label=label, zorder=3,
    )


def _sizes(ax, sizes) -> None:
    ax.set_xticks(range(len(sizes)))
    ax.set_xticklabels([f"n = {s}" for s in sizes])
    ax.set_xlim(-0.5, len(sizes) - 0.5)


def fig1_h1(tables: Path, plt):
    h1 = pd.read_csv(tables / "h1.csv")
    h1 = h1[h1["component"] != "joint"]
    sizes = sorted(h1["size_class"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.6))
    titles = {
        "gap": r"Quality gap: $[\Sigma g^{SF} - \Sigma g^{QL}]$, pref. $-$ avail.",
        "churn": r"Churn: $[\Sigma C^{QL} - \Sigma C^{SF}]$, pref. $-$ avail.",
    }
    for ax, component in zip(axes, ("gap", "churn")):
        data = h1[h1["component"] == component].set_index("size_class")
        for i, size in enumerate(sizes):
            if size in data.index:
                _interval(ax, i, data.loc[size], SINGLE)
        _zero(ax)
        _sizes(ax, sizes)
        ax.set_title(titles[component], loc="left")
    axes[0].set_ylabel("difference (95 % CI)")
    fig.tight_layout()
    return fig


def fig2_h2(tables: Path, plt):
    h2 = pd.read_csv(tables / "h2.csv")
    sizes = sorted(h2["size_class"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.8))
    offsets = {"availability": -0.2, "balanced": 0.0, "preference": 0.2}
    for profile, (colour, marker) in PROFILE_STYLE.items():
        data = h2[h2["profile"] == profile].set_index("size_class")
        for i, size in enumerate(sizes):
            if size not in data.index:
                continue
            row = data.loc[size]
            label = profile if i == 0 else None
            _interval(axes[0], i + offsets[profile], row, colour, marker, label)
            axes[1].plot([i + offsets[profile]], [row["total_burden_diff"]], marker,
                         color=colour, markersize=6, markeredgecolor="white", label=label)
    for ax in axes:
        _zero(ax)
        _sizes(ax, sizes)
    axes[0].set_title("Terminal Gini: HWF − SF (95 % CI)", loc="left")
    axes[0].set_ylabel("difference")
    axes[1].set_title("Total burden: HWF − SF (mean)", loc="left")
    axes[1].legend(frameon=False, loc="best")
    fig.tight_layout()
    return fig


def fig3_h3(tables: Path, plt):
    h3 = pd.read_csv(tables / "h3.csv").set_index("size_class")
    sizes = sorted(h3.index)
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for i, size in enumerate(sizes):
        _interval(ax, i, h3.loc[size], SINGLE)
    _zero(ax)
    _sizes(ax, sizes)
    ax.set_title("D = U(anchored) − U(chained), t = 6..15", loc="left")
    ax.set_ylabel("mean D (95 % CI)")
    fig.tight_layout()
    return fig


def fig4_steps(tables: Path, plt, size_class: int = 40):
    steps = pd.read_csv(tables / "step_table.csv")
    steps = steps[(steps["cell"] == "main") & (steps["size_class"] == size_class)]
    steps = steps[steps["arm"].isin(ARM_COLOURS)]
    profiles = [p for p in ("availability", "balanced", "preference") if p in set(steps["profile"])]
    fig, axes = plt.subplots(2, len(profiles), figsize=(6.3, 4.2), sharex=True, squeeze=False)
    # mean over sequences within instance first (the instance is the unit), then over instances
    per_instance = steps.groupby(["profile", "instance", "arm", "t"])[["g", "C"]].mean().reset_index()
    means = per_instance.groupby(["profile", "arm", "t"])[["g", "C"]].mean().reset_index()
    for column, profile in enumerate(profiles):
        for row, metric in enumerate(("g", "C")):
            ax = axes[row][column]
            for arm, colour in ARM_COLOURS.items():
                line = means[(means["profile"] == profile) & (means["arm"] == arm)]
                if line.empty:
                    continue
                ax.plot(line["t"], line[metric], color=colour, label=ARM_LABELS[arm])
            ax.set_title(f"{profile}: {'quality gap g_t' if metric == 'g' else 'churn C_t'}", loc="left")
            if row == 1:
                ax.set_xlabel("step t")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=len(labels),
               bbox_to_anchor=(0.5, 0.035))
    fig.text(0.01, 0.0, f"Main cell, n = {size_class}; mean over instances. "
             "Lines can coincide: QL and QO have gap 0 by construction; SF and HWF are often close.",
             color=TEXT_2, fontsize=7)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return fig


def fig5_grid(tables: Path, plt):
    grid = pd.read_csv(tables / "sensitivity.csv")
    outcomes = [("gini", "terminal Gini"), ("sum_g", "Σ quality gap"), ("sum_C", "Σ churn")]
    families = [
        ("WQS-chained-l", "λ", ARM_COLOURS["WQS-chained-l2"], "WQS"),
        ("HWF-chained-a", "α", ARM_COLOURS["HWF-chained-a1"], "HWF"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(6.3, 4.0), squeeze=False)
    for row, (prefix, symbol, colour, name) in enumerate(families):
        arms = grid[grid["arm"].str.startswith(prefix)]
        settings = sorted(arms["arm"].unique(), key=lambda a: _setting(a, prefix))
        for column, (outcome, title) in enumerate(outcomes):
            ax = axes[row][column]
            data = arms[arms["outcome"] == outcome].set_index("arm")
            for i, arm in enumerate(settings):
                if arm in data.index:
                    entry = data.loc[arm]
                    _interval(ax, i, {"mean": entry["diff_mean"], "lower": entry["lower"],
                                      "upper": entry["upper"]}, colour)
            _zero(ax)
            ax.set_xticks(range(len(settings)))
            ax.set_xticklabels([f"{symbol} = {arm[len(prefix):]}" for arm in settings])
            ax.set_xlim(-0.5, len(settings) - 0.5)
            ax.set_title(f"{name} − SF: {title}", loc="left")
    fig.text(0.01, 0.01, "Main cell, n = 40, balanced profile; 0 = SF. 95 % CI.",
             color=TEXT_2, fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def _setting(arm: str, prefix: str) -> float:
    numerator, _, denominator = arm[len(prefix):].partition("/")
    return float(numerator) / float(denominator or 1)


DRAW = {
    "fig1_h1": fig1_h1, "fig2_h2": fig2_h2, "fig3_h3": fig3_h3,
    "fig4_steps": fig4_steps, "fig5_grid": fig5_grid,
}


def write_figures(tables: Path, out: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _style(plt)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name in FIGURES:
        fig = DRAW[name](tables, plt)
        for suffix in ("pdf", "png"):
            path = out / f"{name}.{suffix}"
            fig.savefig(path, bbox_inches="tight")
            written.append(path)
        plt.close(fig)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tables", type=Path, help="folder with the analyse.py CSV files")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    for path in write_figures(args.tables, args.out):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
