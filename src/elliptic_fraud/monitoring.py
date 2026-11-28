"""Calibrate label-free drift on development and monitor complete S2 batches."""

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from filelock import FileLock

from .development import DEVELOPMENT_DIR, load_development_export
from .evaluate import evaluation_environment
from .experiments import clean_git_revision
from .explanations import explain_seed_average
from .inference import FrozenSeedAverage, load_seed_average, mean_member_scores
from .ingestion import EllipticDataset, load_scoring_graph
from .model_features import build_feature_set
from .runs import (
    file_digest,
    file_state,
    implementation_digest,
    new_run,
    read_json,
    snapshot_digest,
    write_json,
)
from .schema import EDGES_FILE, FEATURES_FILE, DatasetError

REFERENCE_STEPS = (30, 39)
# Steps 20–29 are compared with the full reference. Each reference step is
# compared with the reference rebuilt without it (leave one step out).
CALIBRATION_STEPS = (20, 39)
REPLAY_STEPS = (40, 49)
FLOOR = 1e-6
ALARM_QUANTILE = 0.95
ROOT = Path("artifacts/experiments/drift-monitoring")
RAW = Path("data/raw")
PREREGISTRATION = Path("docs/experiments/drift-preregistration.md")
PURPOSE = "label-free drift monitoring, exploratory, no model or threshold selection"


def _finite(values: Sequence[float] | np.ndarray | pd.Series) -> np.ndarray:
    array = np.asarray(values, dtype="float64")
    if array.ndim != 1 or not len(array) or not np.isfinite(array).all():
        raise DatasetError("Drift inputs must be finite, nonempty vectors.")
    return array


@dataclass(frozen=True)
class Histogram:
    """Reference cut points, optional constant value and un-smoothed counts."""

    cutpoints: tuple[float, ...]
    constant: float | None
    counts: tuple[int, ...]

    def observed_counts(
        self,
        values: Sequence[float] | np.ndarray | pd.Series,
    ) -> tuple[int, ...]:
        """Count observations with reference edges and open-ended tails."""
        array = _finite(values)
        if self.constant is not None:
            return tuple(
                int(mask.sum())
                for mask in (
                    array < self.constant,
                    array == self.constant,
                    array > self.constant,
                )
            )
        bins = np.searchsorted(self.cutpoints, array, side="right")
        return tuple(
            int(n) for n in np.bincount(bins, minlength=len(self.cutpoints) + 1)
        )

    def psi(self, values: Sequence[float] | np.ndarray | pd.Series) -> float:
        """Compute PSI against the reference counts using the frozen bins."""
        return population_stability_index(self.counts, self.observed_counts(values))


def fit_histogram(values: Sequence[float] | np.ndarray | pd.Series) -> Histogram:
    """Use deciles as interior edges, merging duplicate cuts."""
    array = _finite(values)
    constant = float(array[0]) if np.all(array == array[0]) else None
    edges = (
        ()
        if constant is not None
        else tuple(
            float(cut)
            for cut in np.unique(
                np.quantile(array, np.arange(1, 10) / 10, method="linear")
            )
        )
    )
    bins = Histogram(edges, constant, ())
    return Histogram(edges, constant, bins.observed_counts(array))


def population_stability_index(
    reference_counts: Sequence[int],
    batch_counts: Sequence[int],
    *,
    floor: float = FLOOR,
) -> float:
    """Compute the sum of (q - p) log(q / p) after flooring and renormalising."""
    ref, obs = _finite(reference_counts), _finite(batch_counts)
    if (
        ref.shape != obs.shape
        or np.any(ref < 0)
        or np.any(obs < 0)
        or ref.sum() == 0
        or obs.sum() == 0
        or not 0 < floor < 1
    ):
        raise DatasetError("PSI requires aligned nonnegative counts and a valid floor.")
    p = np.maximum(ref / ref.sum(), floor)
    q = np.maximum(obs / obs.sum(), floor)
    p /= p.sum()
    q /= q.sum()
    return float(np.sum((q - p) * np.log(q / p)))


@dataclass(frozen=True)
class MonitorReference:
    """Frozen score and predictor distributions, monitors and alarm limits.

    Alarms use predictor PSI only. The final model was fitted on the reference
    steps, so reference scores are in-sample and score PSI stays descriptive.
    Predictors that are constant within every reference step (step-level
    variables such as the weak component size) take a new value in every new
    step, so they are measured but excluded from both alarm channels.
    """

    score: Histogram
    predictors: dict[str, Histogram]
    top_features: tuple[str, ...]
    f4_threshold: float
    top_limit: float
    median_limit: float
    step_level: tuple[str, ...] = ()

    @classmethod
    def from_document(cls, document: dict) -> "MonitorReference":
        """Read a reference generated by the matching implementation."""

        def histogram(item: dict) -> Histogram:
            return Histogram(
                tuple(item["cutpoints"]), item["constant"], tuple(item["counts"])
            )

        return cls(
            score=histogram(document["score"]),
            predictors={
                name: histogram(profile)
                for name, profile in document["predictors"].items()
            },
            top_features=tuple(document["top_features"]),
            f4_threshold=document["f4_threshold"],
            top_limit=document["top_limit"],
            median_limit=document["median_limit"],
            step_level=tuple(document["step_level"]),
        )


def step_signals(
    reference: MonitorReference,
    features: pd.DataFrame,
    steps: pd.Series,
    scores: pd.Series,
    edge_counts: Mapping[int, int],
) -> list[dict[str, Any]]:
    """Measure drift and apply the frozen predictor-PSI alarm per complete step."""
    if (
        list(features.columns) != list(reference.predictors)
        or not features.index.is_unique
        or not steps.index.equals(features.index)
        or not scores.index.equals(features.index)
        or steps.isna().any()
        or not scores.between(0, 1).all()
    ):
        raise DatasetError(
            "Scores, steps and predictor columns must match the reference contract."
        )
    rows = []
    for step, batch in features.groupby(steps, sort=True):
        indices = batch.index
        observed = scores.loc[indices]
        feature_psi = {
            name: profile.psi(batch[name])
            for name, profile in reference.predictors.items()
        }
        monitored = [name for name in feature_psi if name not in reference.step_level]
        median_psi = float(np.median([feature_psi[name] for name in monitored]))
        top_psi = float(
            np.median([feature_psi[name] for name in reference.top_features])
        )
        top_alarm = top_psi > reference.top_limit
        median_alarm = median_psi > reference.median_limit
        rows.append(
            {
                "step": int(step),
                "transactions": len(batch),
                "edges": int(edge_counts.get(step, 0)),
                "median_feature_psi": median_psi,
                "top_feature_median_psi": top_psi,
                "top_feature_psi": {
                    name: feature_psi[name] for name in reference.top_features
                },
                "step_level_psi": {
                    name: feature_psi[name] for name in reference.step_level
                },
                # Descriptive only: reference scores are in-sample for the model.
                "score_psi": reference.score.psi(observed),
                "mean_score": float(observed.mean()),
                "share_at_f4": float(observed.ge(reference.f4_threshold).mean()),
                "top_alarm": top_alarm,
                "median_alarm": median_alarm,
                "alarm": top_alarm or median_alarm,
            }
        )
    return rows


def _profiles(
    features: pd.DataFrame,
    scores: pd.Series,
    f4_threshold: float,
    top: tuple,
    step_level: tuple,
) -> dict[str, Any]:
    return {
        "score": fit_histogram(scores),
        "predictors": {name: fit_histogram(features[name]) for name in features},
        "f4_threshold": f4_threshold,
        "top_features": top,
        "step_level": step_level,
    }


def step_level_predictors(features: pd.DataFrame, steps: pd.Series) -> tuple[str, ...]:
    """Name predictors that take one value within every step of the sample."""
    distinct = features.groupby(steps, sort=True).nunique()
    return tuple(name for name in features if distinct[name].max() == 1)


def calibrate_reference(
    features: pd.DataFrame,
    steps: pd.Series,
    scores: pd.Series,
    edge_counts: Mapping[int, int],
    importance: pd.Series,
    f4_threshold: float,
) -> tuple[MonitorReference, list[dict[str, Any]]]:
    """Freeze pooled reference histograms and calibrate limits on dev steps 20–39.

    Steps 20–29 are measured against the full reference (steps 30–39). Each
    reference step is measured against the reference rebuilt without it, so no
    calibration value compares a step with itself. Each limit is the 95th
    percentile of the 20 development values.
    """
    if (
        features.empty
        or not features.index.is_unique
        or not features.index.equals(steps.index)
        or not features.index.equals(scores.index)
        or not scores.between(0, 1).all()
        or not importance.index.is_unique
    ):
        raise DatasetError("Development scores, predictors and steps must be aligned.")
    in_reference = steps.between(*REFERENCE_STEPS)
    if (
        set(steps) != set(range(CALIBRATION_STEPS[0], CALIBRATION_STEPS[1] + 1))
        or set(importance.index) != set(features.columns)
        or not np.isfinite(importance).all()
        or not 0 <= f4_threshold <= 1
    ):
        raise DatasetError(
            "Calibration requires complete development steps 20–39 and predictor importance."
        )
    step_level = step_level_predictors(
        features.loc[in_reference], steps.loc[in_reference]
    )
    candidates = [name for name in importance.index if name not in step_level]
    top = tuple(sorted(candidates, key=lambda name: (-importance[name], name))[:10])

    def profile(mask: pd.Series) -> dict[str, Any]:
        return _profiles(
            features.loc[mask], scores.loc[mask], f4_threshold, top, step_level
        )

    unbounded = {"top_limit": float("inf"), "median_limit": float("inf")}
    full = profile(in_reference)
    comparisons = [(MonitorReference(**full, **unbounded), ~in_reference)]
    for step in range(REFERENCE_STEPS[0], REFERENCE_STEPS[1] + 1):
        held_out = steps.eq(step)
        comparisons.append(
            (
                MonitorReference(**profile(in_reference & ~held_out), **unbounded),
                held_out,
            )
        )

    def measure(limits: dict[str, float]) -> list[dict[str, Any]]:
        rows = []
        for interim, mask in comparisons:
            # Keep each comparison's profiles and apply the chosen limits.
            frozen = MonitorReference(
                score=interim.score,
                predictors=interim.predictors,
                top_features=interim.top_features,
                f4_threshold=interim.f4_threshold,
                step_level=interim.step_level,
                **limits,
            )
            rows.extend(
                step_signals(
                    frozen,
                    features.loc[mask],
                    steps.loc[mask],
                    scores.loc[mask],
                    edge_counts,
                )
            )
        return sorted(rows, key=lambda row: row["step"])

    values = measure(unbounded)
    limits = {
        "top_limit": float(
            np.quantile(
                [row["top_feature_median_psi"] for row in values],
                ALARM_QUANTILE,
                method="linear",
            )
        ),
        "median_limit": float(
            np.quantile(
                [row["median_feature_psi"] for row in values],
                ALARM_QUANTILE,
                method="linear",
            )
        ),
    }
    return MonitorReference(**full, **limits), measure(limits)


def _edge_counts(graph: EllipticDataset, steps: pd.Series) -> dict[int, int]:
    return {
        int(step): int(count)
        for step, count in graph.edges["target_id"].map(steps).value_counts().items()
    }


def _output_guard(output: Path, *inputs: Path) -> None:
    protected = (
        RAW,
        *(Path("artifacts") / name for name in ("models", "scores", "eda", "tracking")),
        *inputs,
    )
    if any(output.resolve().is_relative_to(path.resolve()) for path in protected):
        raise DatasetError(
            "Write monitoring outputs outside input and protected directories."
        )


def _environment() -> dict:
    return {
        **evaluation_environment(),
        "lightgbm": version("lightgbm"),
        "shap": version("shap"),
    }


def _calibrate(development: Path, model_run: Path, output: Path) -> Path:
    _output_guard(output, development, model_run)
    revision = clean_git_revision()
    model_manifest = model_run / "manifest.json"
    model_document = read_json(model_manifest)
    ensemble = load_seed_average(model_run, model_document)
    dataset, manifest = load_development_export(development)
    if any(
        model_document.get(key) != manifest[key]
        for key in ("source_snapshot_sha256", "development_snapshot_sha256")
    ):
        raise DatasetError(
            "The model and reference must identify the same development snapshot."
        )
    metadata = {
        "implementation_sha256": implementation_digest(),
        "model_sha256": ensemble.sha256,
        "model_manifest_sha256": file_digest(model_manifest),
        "feature_set": ensemble.feature_set.manifest(),
        "development_snapshot_sha256": manifest["development_snapshot_sha256"],
        "source_snapshot_sha256": manifest["source_snapshot_sha256"],
        "source_graph_sha256": {
            name: manifest["files_sha256"][name] for name in (FEATURES_FILE, EDGES_FILE)
        },
        "environment": _environment(),
        "reference_steps": REFERENCE_STEPS,
        "calibration_steps": CALIBRATION_STEPS,
        "floor": FLOOR,
        "alarm_quantile": ALARM_QUANTILE,
    }
    key = snapshot_digest(metadata)
    output.mkdir(parents=True, exist_ok=True)
    destination = output / f"reference-{key}"
    path = destination / "reference.json"
    with FileLock(output / f".{key}.lock"):
        if destination.exists():
            if read_json(path).get("config_sha256") != key:
                raise DatasetError("The cached reference has different provenance.")
            return path
        graph = EllipticDataset(
            dataset.transactions.drop(columns="class"), dataset.edges
        )
        features, steps = build_feature_set(graph, ensemble.feature_set, 20, 39)
        scores = mean_member_scores(ensemble.members, features)
        edge_counts = _edge_counts(graph, steps)
        ref_steps = steps.loc[steps.between(*REFERENCE_STEPS)]
        contributions, _, residual = explain_seed_average(
            tuple(member.pipeline for member in ensemble.members),
            features.loc[ref_steps.index],
        )
        importance = contributions.abs().mean()
        reference, calibration = calibrate_reference(
            features, steps, scores, edge_counts, importance, ensemble.threshold
        )
        provenance = {
            **metadata,
            "git_commit": revision,
            "config_sha256": key,
            "top_feature_mean_abs_shap": {
                name: float(importance[name]) for name in reference.top_features
            },
            "max_mean_log_odds_reconstruction_error": residual,
            "reference_transactions": len(ref_steps),
            "reference_median_step_transactions": float(
                ref_steps.value_counts().median()
            ),
            "reference_median_step_edges": float(
                np.median([edge_counts.get(step, 0) for step in ref_steps.unique()])
            ),
        }
        with new_run(output, "reference") as (staging, completed):
            write_json(
                staging / "reference.json",
                {**provenance, "reference": asdict(reference)},
            )
            write_json(
                staging / "calibration.json",
                {"metadata": provenance, "steps": calibration},
            )
        completed.rename(destination)
    return path


def _load_profile(
    source: Path, model_run: Path
) -> tuple[dict, MonitorReference, FrozenSeedAverage]:
    document = read_json(source)
    model_manifest = model_run / "manifest.json"
    if (
        document["implementation_sha256"] != implementation_digest()
        or document["model_manifest_sha256"] != file_digest(model_manifest)
        or document["environment"] != _environment()
        or document["floor"] != FLOOR
    ):
        raise DatasetError(
            "The reference requires its original implementation and frozen model."
        )
    ensemble = load_seed_average(model_run, read_json(model_manifest))
    reference = MonitorReference.from_document(document["reference"])
    if (
        document["model_sha256"] != ensemble.sha256
        or document["feature_set"] != ensemble.feature_set.manifest()
        or reference.f4_threshold != ensemble.threshold
    ):
        raise DatasetError("The frozen model differs from the calibrated reference.")
    return document, reference, ensemble


def _archived_scores(
    path: Path, steps: pd.Series, bounds: tuple[int, int]
) -> pd.Series:
    saved = pd.read_csv(
        path,
        usecols=["tx_id", "time_step", "risk_score"],
        dtype={"tx_id": "string"},
        float_precision="round_trip",
    ).set_index("tx_id")
    saved = saved.loc[saved["time_step"].between(*bounds)]
    if (
        not saved.index.is_unique
        or set(saved.index) != set(steps.index)
        or not np.array_equal(saved.loc[steps.index, "time_step"], steps)
        or not saved["risk_score"].between(0, 1).all()
    ):
        raise DatasetError(
            "Archived S2 scores do not align with the verified graph batch."
        )
    return saved.loc[steps.index, "risk_score"]


def _measure(
    data_dir: Path,
    ensemble: FrozenSeedAverage,
    reference: MonitorReference,
    bounds: tuple[int, int],
    *,
    score_file: Path | None = None,
) -> list[dict[str, Any]]:
    graph = load_scoring_graph(data_dir, ensemble.feature_set.required_columns)
    features, steps = build_feature_set(graph, ensemble.feature_set, *bounds)
    if set(steps) != set(range(bounds[0], bounds[1] + 1)):
        raise DatasetError("Supply complete steps for the specified batch bounds.")
    scores = (
        mean_member_scores(ensemble.members, features)
        if score_file is None
        else _archived_scores(score_file, steps, bounds)
    )
    return step_signals(reference, features, steps, scores, _edge_counts(graph, steps))


def _publish(
    output: Path, reference_sha: str, model_sha: str, rows: list[dict[str, Any]]
) -> Path:
    with new_run(output, "monitor") as (staging, destination):
        write_json(
            staging / "monitoring.json",
            {
                "reference_sha256": reference_sha,
                "model_sha256": model_sha,
                "steps": rows,
            },
        )
    return destination / "monitoring.json"


def _replay(
    source: Path,
    model_run: Path,
    phase5: Path,
    output: Path,
    preregistration_commit: str,
) -> Path:
    _output_guard(output, model_run, source.parent, phase5)
    revision = clean_git_revision()
    ref_sha = file_digest(source)
    approved = subprocess.check_output(
        ["git", "show", f"{preregistration_commit}:{PREREGISTRATION.as_posix()}"],
        text=True,
        encoding="utf-8",
    )
    if revision != preregistration_commit or ref_sha not in approved:
        raise DatasetError(
            "Run the replay from the committed pre-registration with its exact reference."
        )
    document, reference, ensemble = _load_profile(source, model_run)
    phase5_access = read_json(phase5 / "holdout-attempt.json")
    if (
        phase5_access["status"] != "completed"
        or phase5_access["arms"]["s2_lgbm"]["model_sha256"] != ensemble.sha256
        or phase5_access["source_snapshot_sha256"] != document["source_snapshot_sha256"]
    ):
        raise DatasetError("The Phase 5 score archive does not match this reference.")
    run = (phase5 / phase5_access["output"]).resolve()
    if run.parent != phase5.resolve():
        raise DatasetError(
            "The archived replay must come from the recorded Phase 5 directory."
        )
    score_file = run / "s2_lgbm" / "scores.csv"
    output.mkdir(parents=True, exist_ok=True)
    receipt = output / "label-free-attempt.json"
    access = {
        "status": "started",
        "started_at": datetime.now(ZoneInfo("Europe/Madrid")).isoformat(),
        "git_commit": revision,
        "reference_sha256": ref_sha,
        "model_sha256": ensemble.sha256,
        "model_run": model_run.parent.name + "/" + model_run.name,
        "source_snapshot_sha256": document["source_snapshot_sha256"],
        "steps": REPLAY_STEPS,
        "purpose": PURPOSE,
        "phase5_score_path": score_file.as_posix(),
    }
    try:
        with receipt.open("x", encoding="utf-8") as fh:
            json.dump(access, fh, indent=2, allow_nan=False)
            fh.flush()
            os.fsync(fh.fileno())
    except FileExistsError:
        raise DatasetError("A label-free replay is already registered.") from None
    temporary = receipt.with_suffix(".partial")
    try:
        # The expected hashes were saved during the development export.
        # Restrict both verification and ingestion to the two label-free inputs.
        inputs = [RAW / FEATURES_FILE, RAW / EDGES_FILE, score_file]
        before = file_state(inputs)
        for graph_file in inputs[:2]:
            if (
                file_digest(graph_file)
                != document["source_graph_sha256"][graph_file.name]
            ):
                raise DatasetError(
                    "A label-free graph input differs from the frozen snapshot."
                )
        score_sha = file_digest(score_file)
        rows = _measure(RAW, ensemble, reference, REPLAY_STEPS, score_file=score_file)
        if file_state(inputs) != before:
            raise DatasetError("A label-free replay input changed during the read.")
        path = _publish(output, ref_sha, ensemble.sha256, rows)
        record = {
            **access,
            "status": "completed",
            "score_archive_sha256": score_sha,
            "report": path.relative_to(output.resolve()).as_posix(),
            "report_sha256": file_digest(path),
        }
    except BaseException as error:
        write_json(
            temporary, {**access, "status": "failed", "error": type(error).__name__}
        )
        temporary.replace(receipt)
        raise
    write_json(temporary, record)
    temporary.replace(receipt)
    return path


def main(argv: Sequence[str] | None = None) -> int:
    """Run label-free calibration, operational monitoring or the registered replay."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("calibrate", "apply", "replay-phase5"):
        command = commands.add_parser(name)
        command.add_argument("--model-run", type=Path, required=True)
        command.add_argument("--output-dir", type=Path, default=ROOT)
        if name != "calibrate":
            command.add_argument("--reference", type=Path, required=True)
    commands.choices["calibrate"].add_argument(
        "--development-dir", type=Path, default=DEVELOPMENT_DIR
    )
    apply = commands.choices["apply"]
    apply.add_argument("--data-dir", type=Path, required=True)
    apply.add_argument("--first-step", type=int, required=True)
    apply.add_argument("--last-step", type=int, required=True)
    replay = commands.choices["replay-phase5"]
    replay.add_argument(
        "--phase5-root", type=Path, default=Path("artifacts/experiments/phase5-final")
    )
    replay.add_argument("--preregistration-commit", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "calibrate":
            path = _calibrate(args.development_dir, args.model_run, args.output_dir)
        elif args.command == "replay-phase5":
            path = _replay(
                args.reference,
                args.model_run,
                args.phase5_root,
                args.output_dir,
                args.preregistration_commit,
            )
        else:
            _output_guard(
                args.output_dir, args.model_run, args.reference.parent, args.data_dir
            )
            if args.data_dir.resolve() == RAW.resolve():
                raise DatasetError(
                    "Use a separate completed batch, or the registered replay for this release."
                )
            _, reference, model = _load_profile(args.reference, args.model_run)
            rows = _measure(
                args.data_dir, model, reference, (args.first_step, args.last_step)
            )
            path = _publish(
                args.output_dir, file_digest(args.reference), model.sha256, rows
            )
    except (
        DatasetError,
        OSError,
        KeyError,
        ValueError,
        subprocess.SubprocessError,
    ) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(f"Monitoring artifact: {path}")
    print(f"SHA-256: {file_digest(path)}")
    return 0
