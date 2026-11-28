"""Load a frozen scoring pipeline and apply its positive-class decision rule."""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from .model_features import FEATURE_AUDIT, FeatureSet, get_feature_set
from .runs import file_digest, read_json, snapshot_digest
from .schema import DatasetError


@dataclass(frozen=True)
class FrozenModel:
    pipeline: Pipeline
    name: str
    sha256: str
    threshold: float
    feature_set: FeatureSet | None = None


@dataclass(frozen=True)
class FrozenSeedAverage:
    """Ordered members and the verified contract of a version 2 batch ensemble."""

    members: tuple[FrozenModel, ...]
    seeds: tuple[int, ...]
    name: str
    sha256: str
    threshold: float
    feature_set: FeatureSet


def _version_two_contract(manifest: dict) -> FeatureSet:
    schema = manifest.get("feature_set")
    if (
        not isinstance(schema, dict)
        or not isinstance(schema.get("name"), str)
        or not isinstance(schema.get("scenario"), str)
        or not isinstance(manifest.get("params"), dict)
        or not isinstance(manifest.get("fold_protocol"), dict)
        or not manifest["fold_protocol"]
    ):
        raise DatasetError(
            "Invalid version 2 feature set, model params or fold protocol."
        )
    feature_set = get_feature_set(
        schema["name"], schema["scenario"], schema.get("version")
    )
    if schema.get("columns") != list(feature_set.columns):
        raise DatasetError("Training manifest has an incompatible feature order.")
    return feature_set


def load_frozen_model(model_run: Path, manifest: dict) -> FrozenModel:
    """Verify and load a trusted local training artifact with its saved threshold."""
    schema_version = manifest.get("schema_version", 1)
    if type(schema_version) is not int or schema_version not in (1, 2):
        raise DatasetError("Unsupported training manifest schema version.")
    expected = {"xgboost": XGBClassifier, "logistic_regression": LogisticRegression}
    if schema_version == 1:
        schema = manifest.get("features_in_order")
        if not isinstance(schema, dict) or list(schema) != list(FEATURE_AUDIT):
            raise DatasetError("Training manifest has an incompatible feature order.")
        feature_set = None
        columns = list(FEATURE_AUDIT)
        name = manifest.get("winner")
    else:
        feature_set = _version_two_contract(manifest)
        columns = list(feature_set.columns)
        name = manifest.get("model_family")
        expected.update(
            random_forest=RandomForestClassifier, extra_trees=ExtraTreesClassifier
        )
        if name == "lightgbm":
            try:
                from lightgbm import LGBMClassifier
            except ImportError:
                raise DatasetError(
                    "Install elliptic-fraud[lightgbm] to load LightGBM models."
                ) from None
            expected["lightgbm"] = LGBMClassifier
    threshold = manifest.get("threshold")
    if type(threshold) not in (int, float) or not 0 <= threshold <= 1:
        raise DatasetError("Invalid operating threshold in the training manifest.")

    if not isinstance(name, str) or name not in expected:
        raise DatasetError("Training manifest specifies an unsupported model.")
    with (model_run / "model.joblib").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != manifest.get("model_sha256"):
            raise DatasetError("Model SHA-256 differs from the training manifest.")
        stream.seek(0)
        model = joblib.load(stream)
    if (
        not isinstance(model, Pipeline)
        or list(getattr(model, "feature_names_in_", [])) != columns
        or list(getattr(model, "classes_", [])) != [0, 1]
        or not isinstance(model.named_steps.get("classifier"), expected[name])
    ):
        raise DatasetError("Incompatible fitted model, predictors or class order.")
    return FrozenModel(model, name, digest, float(threshold), feature_set)


def predict_scores(model: Pipeline, features: pd.DataFrame) -> pd.Series:
    """Return the illicit-class score for each transaction, preserving its join key."""
    positive = list(model.classes_).index(1)
    scores = pd.Series(
        model.predict_proba(features)[:, positive], index=features.index, name="score"
    )
    if not np.isfinite(scores).all() or not scores.between(0, 1).all():
        raise DatasetError("Model returned an invalid positive-class score.")
    return scores


def mean_member_scores(
    members: Sequence[FrozenModel], features: pd.DataFrame
) -> pd.Series:
    """Average positive-class probabilities in frozen seed order."""
    scores = (
        predict_scores(member.pipeline, features).astype("float64")
        for member in members
    )
    return sum(scores) / len(members)


def load_seed_average(model_run: Path, manifest: dict) -> FrozenSeedAverage:
    """Verify the ensemble descriptor and each ordered LightGBM member."""
    if (
        manifest.get("schema_version") != 2
        or manifest.get("model_family") != "lightgbm"
        or manifest.get("aggregation") != "mean_probability"
    ):
        raise DatasetError("Unsupported batch ensemble manifest.")
    contract = _version_two_contract(manifest)
    params = manifest["params"]
    seeds, rounds = params.get("seeds"), params.get("rounds")
    member_hashes = manifest.get("members")
    manifest_hashes = manifest.get("member_manifest_sha256")
    threshold = manifest.get("threshold")
    if (
        contract.scenario != "S2"
        or not isinstance(seeds, list)
        or not seeds
        or any(type(seed) is not int for seed in seeds)
        or len(set(seeds)) != len(seeds)
        or type(rounds) is not int
        or rounds < 1
        or not isinstance(member_hashes, list)
        or not isinstance(manifest_hashes, list)
        or len(seeds) != len(member_hashes)
        or len(seeds) != len(manifest_hashes)
        or type(threshold) not in (int, float)
        or not 0 <= threshold <= 1
    ):
        raise DatasetError(
            "Invalid member list, rounds or threshold in ensemble manifest."
        )
    digest = snapshot_digest({"members": member_hashes})
    if digest != manifest.get("model_sha256"):
        raise DatasetError("The ensemble member digests do not match its manifest.")

    members = []
    for seed, expected_model, expected_manifest in zip(
        seeds, member_hashes, manifest_hashes, strict=True
    ):
        root = model_run / f"seed-{seed}"
        path = root / "manifest.json"
        if file_digest(path) != expected_manifest:
            raise DatasetError("A LightGBM member manifest changed.")
        metadata = read_json(path)
        member_params = metadata.get("params", {})
        if (
            metadata.get("seed") != seed
            or not isinstance(member_params, dict)
            or member_params.get("random_state") != seed
            or member_params.get("n_estimators") != rounds
            or metadata.get("feature_set") != manifest["feature_set"]
            or metadata.get("model_family") != "lightgbm"
            or metadata.get("model_sha256") != expected_model
            or metadata.get("threshold") != threshold
        ):
            raise DatasetError("A frozen LightGBM member has the wrong contract.")
        members.append(load_frozen_model(root, metadata))
    return FrozenSeedAverage(
        tuple(members), tuple(seeds), "lightgbm", digest, float(threshold), contract
    )
