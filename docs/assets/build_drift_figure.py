"""Render the published drift aggregates without opening data or score files."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from build_figures import (
    BLUE,
    GRID,
    INK,
    MUTED,
    ORANGE,
    PAPER,
    TEAL,
    _published_table,
    heading,
    save,
    style_axis,
)
from matplotlib.ticker import PercentFormatter


def render_drift(report: Path, output: Path) -> None:
    """Plot both alarm channels and the descriptive Phase 5 prevalence."""
    rows = _published_table(report, "Retrospective signals by step")
    limits = {
        row["Signal"]: float(row["Alarm limit"])
        for row in _published_table(report, "Frozen limits")
    }
    steps = [int(row["Step"]) for row in rows]
    if steps != list(range(40, 50)):
        raise ValueError(
            "The published report must contain the ten registered replay steps."
        )

    figure, (psi, prevalence) = plt.subplots(
        2,
        1,
        figsize=(9.5, 6.1),
        sharex=True,
        facecolor=PAPER,
        gridspec_kw={"height_ratios": (2, 1)},
    )
    figure.subplots_adjust(left=0.13, right=0.96, top=0.69, bottom=0.11, hspace=0.24)
    heading(
        figure,
        "Label-free drift around step 43",
        "No alarm in steps 40–49 · frozen development limits · prevalence for context only",
    )
    for axis in (psi, prevalence):
        axis.set_facecolor(PAPER)
        style_axis(axis)
        axis.axvspan(42.5, 49.5, color=GRID, alpha=0.45, lw=0)
        axis.axvline(42.5, color=MUTED, linestyle=":", lw=1)
    for key, short, color, marker in (
        ("Top-feature median PSI", "Top-feature median", BLUE, "o"),
        ("Median predictor PSI", "Median predictor", TEAL, "D"),
    ):
        psi.plot(
            steps,
            [float(row[key]) for row in rows],
            color=color,
            label=f"{short} PSI",
            marker=marker,
            ms=4.5,
            lw=2,
        )
        psi.axhline(
            limits[key], color=color, linestyle="--", lw=1.3, label=f"{short} limit"
        )
    psi.set(ylabel="PSI")
    psi.set_ylim(bottom=0)
    psi.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.015),
        ncol=2,
        frameon=False,
        labelcolor=INK,
        fontsize=9.5,
        borderaxespad=0,
    )

    prevalence.plot(
        steps,
        [float(row["Known illicit prevalence"]) for row in rows],
        color=ORANGE,
        marker="s",
        lw=1.9,
        ms=4,
    )
    prevalence.set(
        xlabel="Replay step",
        ylabel="Known illicit\nprevalence",
        xticks=steps,
        xlim=(39.5, 49.5),
    )
    prevalence.set_ylim(bottom=0)
    prevalence.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
    save(figure, output)


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=root / "drift-by-step.png")
    args = parser.parse_args()
    plt.switch_backend("Agg")
    render_drift(root.parent / "experiments/drift-monitoring.md", args.output)


if __name__ == "__main__":
    main()
