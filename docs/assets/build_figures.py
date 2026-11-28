"""Render the portfolio figures from aggregate reports without reading dataset rows."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

INK = "#172940"
MUTED = "#435972"
PAPER = "#f1f5fa"
GRID = "#d8e3ee"
TEAL = "#087970"
BLUE = "#3d72cc"
ORANGE = "#a94a26"


def style_axis(axis: Axes) -> None:
    """Apply the same typography, grid and background to each plot."""
    axis.set_axisbelow(True)
    axis.grid(axis="y", color=GRID)
    axis.tick_params(colors=MUTED, length=0, pad=6)
    axis.xaxis.label.set_color(MUTED)
    axis.yaxis.label.set_color(MUTED)
    for spine in axis.spines.values():
        spine.set_visible(False)


def heading(figure: Figure, title: str, subtitle: str) -> None:
    """Add a title and the experimental scope to the plot card."""
    figure.text(0.06, 0.94, title, color=INK, fontsize=19, weight="bold", va="top")
    figure.text(0.06, 0.86, subtitle, color=MUTED, fontsize=10.5, va="top")


def save(figure: Figure, path: Path) -> None:
    figure.savefig(path, dpi=165, facecolor=figure.get_facecolor())
    plt.close(figure)


def temporal_plot(periods: pd.DataFrame, windows: dict, path: Path) -> None:
    """Visualize overall volume and known label coverage by time step."""
    figure, (volume, coverage) = plt.subplots(
        2, 1, figsize=(9, 4.9), sharex=True, facecolor=PAPER
    )
    figure.subplots_adjust(left=0.105, right=0.96, top=0.72, bottom=0.14, hspace=0.23)
    heading(
        figure,
        "The Elliptic graph across time",
        "Transaction volume and known-label coverage across the 49 release steps",
    )
    for axis in (volume, coverage):
        style_axis(axis)
        axis.set_facecolor(PAPER)
    for name, colour in zip(
        ("train", "validation", "test"), (BLUE, TEAL, "#6b609b"), strict=True
    ):
        window = windows[name]
        start = window["first_step"]
        end = window["last_step"]
        selected = periods.loc[periods.index.to_series().between(start, end)]
        volume.bar(selected.index, selected["transactions"], width=0.78, color=colour)
        coverage.axvspan(start - 0.5, end + 0.5, color=colour, alpha=0.075, lw=0)
        volume.text(
            (start + end) / 2,
            1.06,
            f"{name.title()} {start}–{end}",
            color=colour,
            ha="center",
            va="bottom",
            transform=volume.get_xaxis_transform(),
            fontsize=10,
            weight="bold",
        )
    coverage.plot(
        periods.index, periods["label_coverage"], color=TEAL, lw=1.8, marker="o", ms=2.8
    )
    volume.set(ylabel="Transactions", xlim=(0.5, 49.5))
    coverage.set(
        ylabel="Labelled share",
        xlabel="Time step",
        xticks=[1, 10, 20, 29, 39, 49],
        ylim=(0, 0.5),
    )
    coverage.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    save(figure, path)


def review_plot(queue: pd.DataFrame, budget: int, path: Path) -> None:
    """Show known outcomes and unlabelled selections at the fixed capacity."""
    figure, axis = plt.subplots(figsize=(9, 3.9), facecolor=PAPER)
    figure.subplots_adjust(left=0.105, right=0.96, top=0.66, bottom=0.16)
    heading(
        figure,
        "What the review queue contained",
        f"Frozen model ranking • {budget:,} review slots per step",
    )
    axis.set_facecolor(PAPER)
    style_axis(axis)
    base = pd.Series(0, index=queue.index)
    for column, label, colour in (
        ("confirmed_illicit", "Known illicit", ORANGE),
        ("confirmed_licit", "Known licit", TEAL),
        ("reviewed_unknown", "Unlabelled", "#a8bad0"),
    ):
        values = queue[column]
        axis.bar(
            queue.index,
            values,
            bottom=base,
            color=colour,
            width=0.6,
            label=f"{label} ({values.sum():,})",
        )
        base += values
    axis.set(xticks=queue.index, xlabel="Test time step", ylabel="Reviews")
    axis.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.025),
        frameon=False,
        ncol=3,
        labelcolor=INK,
        borderaxespad=0,
    )
    save(figure, path)


def shap_plot(summary: dict, path: Path) -> None:
    """Render mean absolute log-odds contributions from the scored batch."""
    labels = {
        "observed_parent_count": "Observed parent count",
        "observed_ancestor_depth": "Observed ancestor depth",
        "max_parent_indegree": "Max. parent indegree",
        "mean_parent_indegree": "Mean parent indegree",
    }
    ordered = pd.Series(summary["mean_abs_shap"]).sort_values()
    figure, axis = plt.subplots(figsize=(9, 3.6), facecolor=PAPER)
    figure.subplots_adjust(left=0.285, right=0.94, top=0.74, bottom=0.2)
    heading(
        figure,
        "What moved the model score",
        f"SHAP on {summary['scored']:,} scored transactions in steps "
        f"{summary['first_step']}–{summary['last_step']}",
    )
    axis.set_facecolor(PAPER)
    style_axis(axis)
    axis.grid(axis="y", visible=False)
    axis.grid(axis="x", color=GRID)
    bars = axis.barh(
        [labels[key] for key in ordered.index], ordered, color=TEAL, height=0.58
    )
    axis.bar_label(bars, fmt="%.3f", padding=5, color=INK, fontsize=10)
    axis.set(
        xlabel="Mean absolute SHAP contribution (log-odds)",
        xlim=(0, ordered.max() * 1.18),
    )
    save(figure, path)


def development_aggregates(path: Path) -> dict:
    """Project the verified Phase 3 fold reports onto published per-step AP."""
    from elliptic_fraud.ablation import load_cached_ablation
    from elliptic_fraud.runs import file_digest, read_json

    report = load_cached_ablation(path)
    arms = []
    for arm in report["arms"]:
        ap = []
        for reference in arm["folds"]:
            digest = reference["config_sha256"]
            fold = read_json(path.parent / digest / "evaluation.json")
            first, last = fold["config"]["fold"]["validation"]
            steps = [str(step) for step in range(first, last + 1)]
            values = fold["validation"]["per_step_ap"]
            if set(steps) != set(values):
                raise ValueError(
                    "A Phase 3 fold lacks its complete per-step AP aggregate."
                )
            ap.append([values[step] for step in steps])
        arms.append(
            {
                "scenario": arm["scenario"],
                "tier": arm["features"],
                "family": arm["family"],
                "mean_step_ap": arm["mean_step_ap"],
                "fold_step_ap": ap,
            }
        )
    return {
        "phase3_aggregate": path.name,
        "phase3_aggregate_sha256": file_digest(path),
        "development_snapshot_sha256": report["development_snapshot_sha256"],
        "validation_steps": [[start, start + 4] for start in (20, 25, 30, 35)],
        "arms": arms,
    }


def _mean_defined(values: np.ndarray, axis: int) -> np.ndarray:
    valid = np.isfinite(values)
    count = valid.sum(axis=axis)
    return np.divide(
        np.nansum(values, axis=axis),
        count,
        out=np.full(count.shape, np.nan),
        where=count > 0,
    )


def ablation_interval(arm: dict) -> tuple[float, float]:
    """Percentile interval from whole steps resampled within each fold."""
    values = np.array(arm["fold_step_ap"], dtype=float)
    if values.shape != (4, 5):
        raise ValueError("Expected five development steps per fold across F1–F4.")
    rng = np.random.default_rng(42)
    sampled = rng.choice(5, size=(4, 1000, 5))
    fold_means = np.stack(
        [
            _mean_defined(row[draws], axis=1)
            for row, draws in zip(values, sampled, strict=True)
        ]
    )
    estimates = _mean_defined(fold_means, axis=0)
    point = _mean_defined(_mean_defined(values, axis=1), axis=0)
    if not np.isclose(point, arm["mean_step_ap"], atol=1e-12, rtol=0):
        raise ValueError("Step AP disagrees with the Phase 3 fold aggregate.")
    lower, upper = np.quantile(estimates[np.isfinite(estimates)], [0.025, 0.975])
    return float(lower), float(upper)


def ablation_plot(dev: dict, path: Path) -> None:
    """Compare both measured families for every nominal development tier."""
    figure, axis = plt.subplots(figsize=(10, 5.7), facecolor=PAPER)
    figure.subplots_adjust(left=0.267, right=0.96, top=0.71, bottom=0.13)
    heading(
        figure,
        "What each tier adds on development",
        "Mean step AP across F1–F4 · 95% step-bootstrap intervals · S2 conditional on A1",
    )
    axis.set_facecolor(PAPER)
    style_axis(axis)
    axis.grid(axis="y", visible=False)
    axis.grid(axis="x", color=GRID)
    arms = dev["arms"]
    tiers = list(dict.fromkeys((row["scenario"], row["tier"]) for row in arms))
    positions = np.arange(len(tiers))
    for family, label, color, shift in (
        ("xgboost", "XGBoost", BLUE, -0.17),
        ("random_forest", "Random Forest", TEAL, 0.17),
    ):
        selected = [row for row in arms if row["family"] == family]
        if [(row["scenario"], row["tier"]) for row in selected] != tiers:
            raise ValueError("The two ablation families must share the same tiers.")
        mean = np.array([row["mean_step_ap"] for row in selected])
        limits = np.array([ablation_interval(row) for row in selected]).T
        axis.barh(positions + shift, mean, color=color, height=0.29, label=label)
        axis.hlines(positions + shift, limits[0], limits[1], color=INK, linewidth=1.4)
        axis.plot(
            limits.ravel(),
            np.tile(positions + shift, 2),
            linestyle="none",
            marker="|",
            ms=5,
            color=INK,
        )
    axis.set(
        xlabel="Mean step AP",
        xlim=(0, 1.02),
        yticks=positions,
        yticklabels=[f"{scenario} · {tier}" for scenario, tier in tiers],
    )
    axis.invert_yaxis()
    axis.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.015),
        frameon=False,
        ncol=2,
        borderaxespad=0,
        labelcolor=INK,
    )
    save(figure, path)


def _published_table(path: Path, title: str) -> list[dict[str, str]]:
    text = path.read_text(encoding="utf-8")
    _, heading_found, body = text.partition(f"## {title}\n")
    if not heading_found:
        raise ValueError(f"Missing published section: {title}")
    section = body.split("\n## ", 1)[0]
    rows = [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in section.splitlines()
        if line.startswith("|")
    ]
    if len(rows) < 3 or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError(f"Malformed published table: {title}")
    return [dict(zip(rows[0], row, strict=True)) for row in rows[2:]]


TEST_ARMS = {
    "S1 legacy XGBoost": ("S1 legacy", MUTED, "o", "--"),
    "S1 T0 XGBoost refit": ("S1 refit", BLUE, "s", ":"),
    "S2 Random Forest": ("S2 RF", ORANGE, "^", "-."),
    "S2 LightGBM (5 seeds)": ("S2 LightGBM", TEAL, "D", "-"),
}


def _line_plot(
    series: dict[str, list[float]],
    steps: list[int],
    title: str,
    subtitle: str,
    y_label: str,
    path: Path,
    *,
    test: bool = False,
    logarithmic: bool = False,
    ap: bool = False,
) -> None:
    figure, axis = plt.subplots(figsize=(9.5, 4.65), facecolor=PAPER)
    figure.subplots_adjust(left=0.12, right=0.96, top=0.68, bottom=0.14)
    heading(figure, title, subtitle)
    axis.set_facecolor(PAPER)
    style_axis(axis)
    if test:
        axis.axvspan(42.5, steps[-1] + 0.5, color=GRID, alpha=0.35, lw=0)
        axis.axvline(42.5, color=MUTED, lw=1, linestyle=":")
    else:
        for boundary in (24.5, 29.5, 34.5):
            axis.axvline(boundary, color=GRID, lw=1)
    styles = list(TEST_ARMS.values())
    for index, (key, values) in enumerate(series.items()):
        label, color, marker, line = TEST_ARMS.get(key, styles[index % len(styles)])
        if key == "Random expected":
            color, marker, line = INK, "x", "--"
        if key not in TEST_ARMS:
            label = key
        axis.plot(
            steps,
            values,
            label=label,
            color=color,
            marker=marker,
            linestyle=line,
            lw=2,
            ms=4,
        )
    if logarithmic:
        axis.set_yscale("log")
        axis.set_ylim(bottom=0.8)
        axis.axhline(5, color=MUTED, linestyle="--", lw=1)
    if ap:
        axis.set_ylim(-0.025, 1.03)
    axis.set(
        xlabel="Validation step" if not test else "Test step",
        ylabel=y_label,
        xlim=(steps[0] - 0.5, steps[-1] + 0.5),
        xticks=steps if test else steps[::2] + steps[-1:],
    )
    axis.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.02),
        frameon=False,
        ncol=3,
        borderaxespad=0,
        labelcolor=INK,
        fontsize=9.5,
    )
    save(figure, path)


def _test_series(rows: list[dict[str, str]], column: str) -> dict[str, list[float]]:
    data = {}
    for arm in TEST_ARMS:
        values = [row for row in rows if row["Arm"] == arm]
        if [int(row["Step"]) for row in values] != list(range(40, 50)):
            raise ValueError(f"Missing or misordered test steps for {arm}.")
        data[arm] = [
            float(row[column]) if row[column] != "—" else np.nan for row in values
        ]
    return data


def predictive_figures(dev: dict, test_report: Path, output: Path) -> None:
    """Build the predictive figures from publication-safe aggregates."""
    ablation_plot(dev, output / "tier-ablation.png")
    indexed = {(row["tier"], row["family"]): row for row in dev["arms"]}
    series = {
        name: [
            value for fold in indexed[tier, family]["fold_step_ap"] for value in fold
        ]
        for name, tier, family in (
            ("S1 T0 XGBoost", "T0", "xgboost"),
            ("S2 T1b RF", "T1b", "random_forest"),
            ("S2 T2 RF", "T2", "random_forest"),
            ("S2 T1b+T2+T3 RF", "T1b+T2+T3", "random_forest"),
        )
    }
    _line_plot(
        series,
        list(range(20, 40)),
        "Step AP on development",
        "Walk-forward validation F1–F4 · S2 conditional on A1",
        "Illicit AP",
        output / "development-step-ap.png",
        ap=True,
    )
    ap_rows = _published_table(test_report, "Per-step AP and Q-lab precision / recall")
    queue_rows = _published_table(
        test_report, "Per-step Q-all outcomes and cutoff ties at K=50"
    )
    steps = list(range(40, 50))
    _line_plot(
        _test_series(ap_rows, "AP"),
        steps,
        "Step AP on the registered test",
        "Shading starts at step 43 · one registered evaluation · S2 conditional on A1",
        "Illicit AP",
        output / "test-step-ap.png",
        test=True,
        ap=True,
    )
    hits = _test_series(queue_rows, "Illicit")
    expected = _test_series(queue_rows, "Random hits expected")
    random_line = expected["S1 legacy XGBoost"]
    if any(values != random_line for values in expected.values()):
        raise ValueError(
            "Uniform random expectations differ across the shared test rows."
        )
    _line_plot(
        {**hits, "Random expected": random_line},
        steps,
        "Top-50 hits versus uniform random",
        "Known illicit hits at 50 reviews per step · S2 conditional on A1",
        "Known illicit hits",
        output / "queue-vs-random.png",
        test=True,
    )
    _line_plot(
        _test_series(queue_rows, "Tied at cut"),
        steps,
        "Ties at the top-50 cutoff",
        "Dashed line marks five ties · shaded steps start at 43 · S2 conditional on A1",
        "Transactions tied at cut (log scale)",
        output / "cutoff-ties.png",
        test=True,
        logarithmic=True,
    )


def _legacy_figures(args: argparse.Namespace) -> None:
    metrics = json.loads((args.model_run / "metrics.json").read_text(encoding="utf-8"))
    manifest = json.loads(
        (args.model_run / "manifest.json").read_text(encoding="utf-8")
    )
    summary = json.loads((args.score_run / "summary.json").read_text(encoding="utf-8"))
    if summary["model_sha256"] != manifest["model_sha256"]:
        raise ValueError(
            "The scoring report and training report must refer to the same model."
        )
    periods = pd.read_csv(args.eda_run / "time_steps.csv", index_col="time_step")
    queue = pd.read_csv(args.model_run / "test_by_step.csv", index_col="time_step")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    temporal_plot(
        periods, metrics["windows"], args.output_dir / "temporal-coverage.png"
    )
    review_plot(
        queue,
        metrics["test"]["review_queue"]["budget_per_step"],
        args.output_dir / "review-queue.png",
    )
    shap_plot(summary, args.output_dir / "shap-importance.png")


def main() -> None:
    assets = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eda_run", nargs="?", type=Path)
    parser.add_argument("model_run", nargs="?", type=Path)
    parser.add_argument("score_run", nargs="?", type=Path)
    parser.add_argument("--output-dir", type=Path, default=assets)
    parser.add_argument(
        "--phase3-aggregate",
        type=Path,
        help="refresh development plot inputs from completed fold aggregates",
    )
    args = parser.parse_args()
    plt.switch_backend("Agg")
    local = (args.eda_run, args.model_run, args.score_run)
    if any(local):
        if not all(local) or args.phase3_aggregate:
            parser.error(
                "Provide all three legacy aggregate directories or use the default figures."
            )
        _legacy_figures(args)
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source = assets / "development-aggregates.json"
    if args.phase3_aggregate:
        dev = development_aggregates(args.phase3_aggregate)
        target = args.output_dir / source.name
        target.write_text(
            json.dumps(dev, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    else:
        dev = json.loads(source.read_text(encoding="utf-8"))
    predictive_figures(
        dev, assets.parent / "experiments/phase5-final-evaluation.md", args.output_dir
    )


if __name__ == "__main__":
    main()
