import json
import logging
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from elliptic_fraud import train
from elliptic_fraud.api import create_app
from elliptic_fraud.ingestion import EllipticDataset
from elliptic_fraud.observability import LOGGER_NAME
from elliptic_fraud.runs import read_json


@pytest.fixture
def legacy(model_input: Path, tmp_path: Path) -> Path:
    return train.run_training(model_input, tmp_path / "training")


@pytest.fixture
def payload(periods: EllipticDataset) -> dict:
    ids = periods.transactions.loc[periods.transactions["time_step"].eq(40), "tx_id"]
    edges = periods.edges.loc[periods.edges["target_id"].isin(ids)]
    return {
        "transaction_id": ids.iloc[2],
        "transactions": ids.tolist(),
        "funding_edges": edges.to_dict("records"),
    }


def sample(text: str, name: str, **labels: str) -> float:
    """Read one sample value from the Prometheus text exposition."""
    for line in text.splitlines():
        if not line.startswith(name + "{") and not line.startswith(name + " "):
            continue
        found = dict(re.findall(r'(\w+)="([^"]*)"', line.split(" ")[0]))
        if all(found.get(key) == value for key, value in labels.items()):
            return float(line.rsplit(" ", 1)[1])
    raise AssertionError(f"No sample {name} {labels}")


def test_metrics_count_requests_latency_scores_and_loaded_models(
    legacy: Path, payload: dict
) -> None:
    sha = read_json(legacy / "manifest.json")["model_sha256"]
    with TestClient(create_app(legacy)) as client:
        for _ in range(2):
            assert client.post("/v1/score", json=payload).status_code == 200
        assert client.post("/v1/score", json={"bad": 1}).status_code == 422
        assert client.get("/ready").json() == {
            "status": "ready",
            "s1_score": True,
            "s2_triage": False,
        }
        text = client.get("/metrics").text
    route = {"route": "/v1/score", "method": "POST"}
    assert sample(text, "elliptic_http_requests_total", **route, status="200") == 2
    assert sample(text, "elliptic_http_requests_total", **route, status="422") == 1
    assert sample(text, "elliptic_http_request_duration_seconds_count", **route) == 3
    assert sample(text, "elliptic_model_scores_count", endpoint="v1_score") == 2
    assert sample(text, "elliptic_transactions_scored_total", endpoint="v1_score") == 2
    assert sample(text, "elliptic_model_info", scenario="S1", model_sha256=sha) == 1
    assert 'route="/metrics"' not in text


def test_request_ids_are_echoed_or_generated(legacy: Path) -> None:
    with TestClient(create_app(legacy)) as client:
        assert client.get("/health", headers={"X-Request-ID": "trace-42"}).headers[
            "X-Request-ID"
        ] == ("trace-42")
        for header in ({}, {"X-Request-ID": "bad id with spaces"}):
            generated = client.get("/health", headers=header).headers["X-Request-ID"]
            assert re.fullmatch(r"[0-9a-f]{32}", generated)


def test_logs_are_json_lines_without_transaction_content(
    legacy: Path, payload: dict, caplog: pytest.LogCaptureFixture
) -> None:
    with (
        caplog.at_level(logging.INFO, logger=LOGGER_NAME),
        TestClient(create_app(legacy)) as client,
    ):
        client.post("/v1/score", json=payload, headers={"X-Request-ID": "trace-7"})
    records = [json.loads(r.getMessage()) for r in caplog.records]
    assert records[0]["event"] == "startup"
    (request,) = [r for r in records if r["event"] == "http_request"]
    assert request["request_id"] == "trace-7"
    assert request["route"] == "/v1/score" and request["status"] == 200
    assert request["duration_ms"] >= 0
    text = caplog.text
    assert not any(tx_id in text for tx_id in payload["transactions"])
