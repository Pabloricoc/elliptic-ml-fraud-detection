"""Score Elliptic time steps with a trusted local Phase 2 model."""

import argparse
import platform
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import pandas as pd
import xgboost

from .explanations import explain_scores, explain_seed_average, plot_importance
from .inference import (
    FrozenSeedAverage,
    load_frozen_model,
    load_seed_average,
    mean_member_scores,
    predict_scores,
)
from .ingestion import load_scoring_graph
from .model_evaluation import rank_transactions
from .model_features import build_feature_set, scoring_features
from .runs import (
    file_digest,
    file_state,
    implementation_digest,
    new_run,
    read_json,
    write_json,
)
from .schema import EDGES_FILE, FEATURES_FILE, TIME_STEPS, DatasetError


def ranked_batch_scores(
    steps: pd.Series, scores: pd.Series, seed: int, budget: int, threshold: float
) -> pd.DataFrame:
    """Apply the batch policy to scores already computed for a window."""
    ranked = rank_transactions(steps, scores, seed)
    ranked["above_threshold"] = ranked["risk_score"].ge(threshold)
    ranked["in_review_queue"] = ranked["review_rank"].le(budget)
    return ranked


def score_batch(
    model_run: Path,
    data_dir: Path,
    output_dir: Path,
    *,
    first_step: int | None = None,
    last_step: int | None = None,
) -> Path:
    """Score complete steps and write a private capacity-limited review queue."""
    if any(
        output_dir.resolve().is_relative_to(p.resolve()) for p in (data_dir, model_run)
    ):
        raise DatasetError(
            "Choose a scoring output directory outside the inputs and model run."
        )
    manifest_path = model_run / "manifest.json"
    paths = [data_dir / FEATURES_FILE, data_dir / EDGES_FILE]
    before = file_state([manifest_path, *paths])
    manifest = read_json(manifest_path)
    ensemble = (
        load_seed_average(model_run, manifest) if "aggregation" in manifest else None
    )
    if ensemble is not None and (first_step is None or last_step is None):
        raise DatasetError("Specify both step bounds for the S2 ensemble batch.")
    try:
        start, end = manifest["windows_inclusive"]["test"]
        budget, seed = (
            manifest["review_budget_per_step"],
            manifest["seed"] if ensemble is None else ensemble.seeds[0],
        )
    except (KeyError, ValueError, TypeError) as exc:
        raise DatasetError(
            "Training manifest lacks a valid window, seed or budget."
        ) from exc
    first = start if first_step is None else first_step
    last = end if last_step is None else last_step
    if (
        type(first) is not int
        or type(last) is not int
        or first not in TIME_STEPS
        or last not in TIME_STEPS
        or first > last
    ):
        raise DatasetError("Choose an inclusive scoring window from 1 to 49.")
    if type(budget) is not int or budget < 1 or type(seed) is not int:
        raise DatasetError("Invalid review budget or seed in the training manifest.")
    frozen = ensemble or load_frozen_model(model_run, manifest)
    threshold = frozen.threshold
    feature_set = frozen.feature_set
    if feature_set is None:
        graph = load_scoring_graph(data_dir)
        features, steps = scoring_features(graph, first, last)
    else:
        graph = load_scoring_graph(data_dir, feature_set.required_columns)
        features, steps = build_feature_set(graph, feature_set, first, last)
    input_hashes = {path.name: file_digest(path) for path in paths}
    training_manifest_hash = file_digest(manifest_path)
    if before != file_state([manifest_path, *paths]):
        raise DatasetError("An input changed during batch ingestion.")
    scores = (
        mean_member_scores(frozen.members, features)
        if isinstance(frozen, FrozenSeedAverage)
        else predict_scores(frozen.pipeline, features).astype("float64")
    )
    ranked = ranked_batch_scores(steps, scores, seed, budget, threshold)
    queue = ranked.loc[ranked["in_review_queue"]]
    summary = {
        "created_utc": datetime.now(UTC).isoformat(),
        "model": frozen.name,
        "model_sha256": frozen.sha256,
        "training_manifest_sha256": training_manifest_hash,
        "implementation_sha256": implementation_digest(),
        "input_files_sha256": input_hashes,
        "first_step": first,
        "last_step": last,
        "threshold": threshold,
        "budget_per_step": budget,
        "seed": seed,
        "features": list(features.columns),
        "scored": len(ranked),
        "above_threshold": int(ranked["above_threshold"].sum()),
        "queued": len(queue),
        "environment": {
            "python": platform.python_version(),
            "packages": {
                **{
                    name: version(name)
                    for name in (
                        "elliptic-fraud",
                        "shap",
                        "scikit-learn",
                        "joblib",
                        "numpy",
                        "pandas",
                    )
                },
                "xgboost": xgboost.__version__,
            },
        },
    }
    if feature_set is not None:
        summary["feature_set"] = feature_set.manifest()
        if feature_set.scenario == "S2":
            summary["availability_assumption"] = "conditional on A1"
    if frozen.name == "lightgbm":
        summary["environment"]["packages"]["lightgbm"] = version("lightgbm")
    if isinstance(frozen, FrozenSeedAverage):
        contributions, base, residual = explain_seed_average(
            tuple(member.pipeline for member in frozen.members), features
        )
        summary.update(
            aggregation="mean_probability",
            member_seeds=frozen.seeds,
            explanation_target="mean_member_log_odds",
            max_mean_log_odds_reconstruction_error=residual,
        )
    else:
        contributions, base, residual = explain_scores(
            frozen.pipeline, features, scores
        )
        summary["max_score_reconstruction_error"] = residual
    units = "probability" if base.name == "base_probability" else "log-odds"
    importance = contributions.abs().mean().sort_values(ascending=False)
    queue = queue.join(features).join(base).join(contributions.add_prefix("shap_"))
    summary.update(explanation_units=units, mean_abs_shap=importance.to_dict())
    with new_run(output_dir, "score") as (staging, destination):
        ranked.to_csv(staging / "scores.csv")
        queue.to_csv(staging / "review_queue.csv")
        write_json(staging / "summary.json", summary)
        plot_path = staging / "shap_importance.png"
        plot_values = (
            importance.head(15) if isinstance(frozen, FrozenSeedAverage) else importance
        )
        if units == "probability":
            plot_importance(plot_values, plot_path, units=units)
        else:
            plot_importance(plot_values, plot_path)
    return destination


def main(argv: Sequence[str] | None = None) -> int:
    """Produce a private batch run using the saved model and validation threshold."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-run", required=True, type=Path, help="trusted local training run"
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/scores"))
    parser.add_argument(
        "--first-step",
        type=int,
        help="inclusive start, defaults to the model's test start",
    )
    parser.add_argument(
        "--last-step", type=int, help="inclusive end, defaults to the model's test end"
    )
    args = parser.parse_args(argv)
    try:
        run = score_batch(
            args.model_run,
            args.data_dir,
            args.output_dir,
            first_step=args.first_step,
            last_step=args.last_step,
        )
    except (DatasetError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(f"Scoring run written to {run}")
    return 0
