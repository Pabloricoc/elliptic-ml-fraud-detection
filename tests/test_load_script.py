import importlib.util
import json
from graphlib import TopologicalSorter
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "load_test.py"
spec = importlib.util.spec_from_file_location("load_test", SCRIPT)
load_test = importlib.util.module_from_spec(spec)
spec.loader.exec_module(load_test)


def test_synthetic_payloads_are_acyclic_and_match_the_api_contract() -> None:
    rng = np.random.default_rng(0)
    score = json.loads(load_test.score_payload(rng, 64))
    ids = set(score["transactions"])
    assert score["transaction_id"] in ids and len(ids) == 64
    parents: dict[str, set[str]] = {tx_id: set() for tx_id in ids}
    for edge in score["funding_edges"]:
        assert edge["source_id"] in ids and edge["target_id"] in ids
        parents[edge["target_id"]].add(edge["source_id"])
    list(TopologicalSorter(parents).static_order())  # raises on a cycle

    triage = json.loads(load_test.triage_payload(rng, 100))
    assert len(triage["transactions"]) == 100
    assert all(len(item["features"]) == 165 for item in triage["transactions"])
    known = {item["transaction_id"] for item in triage["transactions"]}
    assert all(
        edge["source_id"] in known and edge["target_id"] in known
        for edge in triage["funding_edges"]
    )
