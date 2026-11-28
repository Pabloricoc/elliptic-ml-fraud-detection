"""Explain fitted pipelines in their native positive-class output units."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .schema import DatasetError

try:
    from lightgbm import LGBMClassifier
except (ImportError, OSError):
    LGBMClassifier = None


def _native_explanations(
    model: Pipeline, features: pd.DataFrame
) -> tuple[pd.DataFrame, pd.Series]:
    classifier = model.named_steps["classifier"]
    probability_units = isinstance(
        classifier, (RandomForestClassifier, ExtraTreesClassifier)
    )
    if (
        isinstance(classifier, XGBClassifier)
        or probability_units
        or (LGBMClassifier is not None and isinstance(classifier, LGBMClassifier))
    ) and len(model.steps) == 1:
        # For sklearn forests, the trees' raw output is the class probability.
        explainer = shap.TreeExplainer(
            classifier, feature_perturbation="tree_path_dependent", model_output="raw"
        )
        result = explainer(features)
    elif isinstance(classifier, LogisticRegression):
        scaler = model.named_steps.get("scale")
        if (
            len(model.steps) != 2
            or not isinstance(scaler, StandardScaler)
            or not scaler.with_mean
        ):
            raise DatasetError(
                "Linear explanations require a fitted, mean-centering StandardScaler."
            )
        # The fitted scaler maps the labelled training feature means to zero.
        reference = np.zeros((1, features.shape[1]))
        explainer = shap.LinearExplainer(classifier, reference)
        result = explainer(scaler.transform(features))
    else:
        raise DatasetError("Unsupported fitted pipeline for explanations.")

    values, base_values = result.values, result.base_values
    if probability_units:
        positive = list(model.classes_).index(1)
        values, base_values = values[:, :, positive], base_values[:, positive]
    contributions = pd.DataFrame(
        values, index=features.index, columns=features.columns, dtype="float64"
    )
    base = pd.Series(
        base_values,
        index=features.index,
        dtype="float64",
        name="base_probability" if probability_units else "base_log_odds",
    )
    return contributions, base


def explain_scores(
    model: Pipeline,
    features: pd.DataFrame,
    scores: pd.Series,
) -> tuple[pd.DataFrame, pd.Series, float]:
    """Return signed SHAP contributions, named base values and score residual."""
    contributions, base = _native_explanations(model, features)
    margin = base.to_numpy() + contributions.to_numpy().sum(axis=1)
    reconstructed = (
        margin if base.name == "base_probability" else np.exp(-np.logaddexp(0, -margin))
    )
    residual = float(
        np.max(np.abs(reconstructed - scores.loc[features.index].to_numpy()))
    )
    if not np.isfinite(residual) or residual > 2e-6:
        raise DatasetError(
            "SHAP contributions do not reconstruct the saved model's scores."
        )
    return contributions, base, residual


def explain_seed_average(
    models: Sequence[Pipeline], features: pd.DataFrame
) -> tuple[pd.DataFrame, pd.Series, float]:
    """Average member TreeSHAP in log-odds and check the mean raw margin."""
    if not models:
        raise DatasetError("Seed-average explanations require fitted LightGBM members.")
    mean_contributions = np.zeros(features.shape, dtype="float64")
    mean_base = np.zeros(len(features), dtype="float64")
    mean_margin = np.zeros(len(features), dtype="float64")
    for model in models:
        classifier = model.named_steps.get("classifier")
        if LGBMClassifier is None or not isinstance(classifier, LGBMClassifier):
            raise DatasetError(
                "Seed-average explanations require fitted LightGBM members."
            )
        contributions, base = _native_explanations(model, features)
        mean_contributions += contributions.to_numpy()
        mean_base += base.to_numpy()
        mean_margin += classifier.predict(features, raw_score=True)
    mean_contributions /= len(models)
    mean_base /= len(models)
    mean_margin /= len(models)
    residual = float(
        np.max(np.abs(mean_base + mean_contributions.sum(axis=1) - mean_margin))
    )
    if not np.isfinite(residual) or residual > 2e-6:
        raise DatasetError(
            "Averaged TreeSHAP does not reconstruct the mean member log-odds."
        )
    return (
        pd.DataFrame(
            mean_contributions, index=features.index, columns=features.columns
        ),
        pd.Series(mean_base, index=features.index, name="base_log_odds"),
        residual,
    )


def plot_importance(
    importance: pd.Series, path: Path, *, units: str = "log-odds"
) -> None:
    """Plot aggregate mean absolute SHAP values across all scored transactions."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    ordered = importance.sort_values()
    figure = Figure(figsize=(7, 3.5), layout="constrained")
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    ax.barh(
        [name.replace("_", " ") for name in ordered.index], ordered, color="#006b86"
    )
    ax.set(
        xlabel=f"Mean absolute SHAP value ({units})",
        title="Feature contributions across the scored batch",
    )
    figure.savefig(path, dpi=150)
