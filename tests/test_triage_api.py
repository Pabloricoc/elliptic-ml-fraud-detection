import csv
import subprocess
import sys
from pathlib import Path
from shutil import copyfile

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from xgboost import XGBClassifier

from elliptic_fraud import train
from elliptic_fraud.api import create_app
from elliptic_fraud.development import export_development, load_development_export
from elliptic_fraud.folds import slice_development
from elliptic_fraud.inference import FrozenModel
from elliptic_fraud.phase5_models import S1_TIER, _fit, _training_window, freeze_models
from elliptic_fraud.runs import read_json
from elliptic_fraud.schema import EDGES_FILE, FEATURES_FILE
from elliptic_fraud.scoring import score_batch
from elliptic_fraud.train import BOOST_PARAMS


@pytest.fixture
def ensemble(model_input: Path, tmp_path: Path) -> Path:
    """Freeze a small synthetic S2 five-seed ensemble on development steps."""
    directory = tmp_path / "development"
    export_development(model_input, directory)
    dataset, manifest = load_development_export(directory)
    window = _training_window(dataset, S1_TIER)
    pipeline = _fit(XGBClassifier(**BOOST_PARAMS), slice_development(window, (1, 29)))
    legacy = FrozenModel(pipeline, "xgboost", "synthetic", 0.5)
    provenance = {
        "git_commit": "synthetic",
        "approval_commit": "synthetic",
        "source_snapshot_sha256": manifest["source_snapshot_sha256"],
        "environment": {"synthetic": True},
    }
    frozen = freeze_models(dataset, tmp_path / "experiment", provenance, legacy)
    return frozen / "s2_lgbm"


def step_payload(model_input: Path, step: int) -> dict:
    with (model_input / FEATURES_FILE).open(newline="") as stream:
        rows = [row for row in csv.reader(stream) if int(row[1]) == step]
    ids = {row[0] for row in rows}
    edges = pd.read_csv(model_input / EDGES_FILE, dtype="string")
    edges = edges.loc[edges["txId2"].isin(ids)]
    return {
        "transactions": [
            {"transaction_id": row[0], "features": [float(v) for v in row[2:]]}
            for row in rows
        ],
        "funding_edges": [
            {"source_id": source, "target_id": target}
            for source, target in edges.itertuples(index=False)
        ],
    }


@pytest.mark.parametrize("periods", [tuple(range(1, 50))], indirect=True)
def test_triage_matches_batch_scoring_ranks_and_explanations(
    model_input: Path, ensemble: Path, tmp_path: Path
) -> None:
    legacy = train.run_training(model_input, tmp_path / "legacy")
    label_free = tmp_path / "label-free"
    label_free.mkdir()
    for name in (FEATURES_FILE, EDGES_FILE):
        copyfile(model_input / name, label_free / name)
    batch = score_batch(
        ensemble, label_free, tmp_path / "batch", first_step=40, last_step=40
    )
    queue = pd.read_csv(
        batch / "review_queue.csv",
        dtype={"tx_id": "string"},
        float_precision="round_trip",
    ).set_index("tx_id")
    manifest = read_json(ensemble / "manifest.json")
    payload = step_payload(model_input, 40)
    with TestClient(create_app(legacy, ensemble)) as client:
        assert (
            client.get("/health").json()["triage_model_sha256"]
            == (manifest["model_sha256"])
        )
        response = client.post("/v2/triage", json=payload)
        assert response.status_code == 200, response.text
        body = response.json()
    assert body["availability_assumption"] == "conditional on A1"
    assert body["model_sha256"] == manifest["model_sha256"]
    assert body["threshold"] == manifest["threshold"]
    assert body["review_budget"] == manifest["review_budget_per_step"]
    assert body["scored"] == len(payload["transactions"])
    assert body["max_explanation_residual"] < 2e-6
    assert [row["transaction_id"] for row in body["queue"]] == list(
        queue.sort_values("review_rank").index
    )
    for row in body["queue"]:
        expected = queue.loc[row["transaction_id"]]
        assert row["review_rank"] == expected["review_rank"]
        assert row["risk_score"] == pytest.approx(expected["risk_score"], abs=1e-12)
        assert row["above_threshold"] == expected["above_threshold"]
        assert row["base_log_odds"] == pytest.approx(expected["base_log_odds"])
        assert len(row["top_contributions"]) == 5
        for item in row["top_contributions"]:
            assert item["shap_log_odds"] == pytest.approx(
                expected[f"shap_{item['feature']}"], abs=1e-9
            )
        magnitudes = [abs(item["shap_log_odds"]) for item in row["top_contributions"]]
        assert magnitudes == sorted(magnitudes, reverse=True)


@pytest.mark.parametrize("periods", [tuple(range(1, 50))], indirect=True)
def test_triage_validates_batches_and_capacity(
    model_input: Path, ensemble: Path, tmp_path: Path
) -> None:
    legacy = train.run_training(model_input, tmp_path / "legacy")
    payload = step_payload(model_input, 40)
    first = payload["transactions"][0]
    with TestClient(create_app(legacy, ensemble)) as client:
        limited = client.post(
            "/v2/triage", json={**payload, "review_budget": 2, "explain": False}
        ).json()
        assert [row["review_rank"] for row in limited["queue"]] == [1, 2]
        assert all(row["top_contributions"] == [] for row in limited["queue"])
        assert limited["explanation_units"] is None
        for bad in [
            {"transactions": [first, first]},
            {"transactions": [{**first, "features": first["features"][:-1]}]},
            {"funding_edges": [{"source_id": "999999", "target_id": "999998"}]},
            {"review_budget": 0},
            {"class": "1"},
        ]:
            assert client.post("/v2/triage", json={**payload, **bad}).status_code == 422


def test_serving_never_imports_plotting_libraries_at_startup() -> None:
    # A read-only container has no writable matplotlib directory, so the API
    # must start without importing SHAP or matplotlib.
    code = (
        "import sys, elliptic_fraud.api\n"
        "assert not {'shap', 'matplotlib'} & set(sys.modules), sys.modules.keys()"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_triage_is_unavailable_without_a_configured_ensemble(
    model_input: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ELLIPTIC_TRIAGE_RUN", raising=False)
    legacy = train.run_training(model_input, tmp_path / "legacy")
    with TestClient(create_app(legacy)) as client:
        assert "triage_model_sha256" not in client.get("/health").json()
        response = client.post(
            "/v2/triage",
            json={
                "transactions": [{"transaction_id": "1", "features": [0.0] * 165}],
                "funding_edges": [],
            },
        )
        assert response.status_code == 503
