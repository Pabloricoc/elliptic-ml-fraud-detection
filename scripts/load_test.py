"""Measure latency and throughput of a running service with synthetic requests.

Every payload is random: no Elliptic record is sent. Start the service first,
for example with both models mounted, then run:

    python scripts/load_test.py --url http://127.0.0.1:8000 --output results.json
"""

import argparse
import json
import os
import platform
import statistics
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

FEATURES = 165


def random_dag(ids: list[str], rng: np.random.Generator, ratio: float) -> list[dict]:
    """Edges only point from earlier to later IDs, so the graph has no cycle."""
    count = int(len(ids) * ratio)
    sources = rng.integers(0, len(ids) - 1, size=count)
    targets = sources + 1 + rng.integers(0, 50, size=count)
    keep = targets < len(ids)
    pairs = {
        (int(s), int(t)) for s, t in zip(sources[keep], targets[keep], strict=True)
    }
    return [{"source_id": ids[s], "target_id": ids[t]} for s, t in sorted(pairs)]


def score_payload(rng: np.random.Generator, nodes: int) -> bytes:
    ids = [f"{index:06d}" for index in range(1, nodes + 1)]
    body = {
        "transaction_id": ids[-1],
        "transactions": ids,
        "funding_edges": random_dag(ids, rng, 1.2),
    }
    return json.dumps(body).encode("utf-8")


def triage_payload(rng: np.random.Generator, transactions: int) -> bytes:
    ids = [f"{index:07d}" for index in range(1, transactions + 1)]
    values = rng.normal(size=(transactions, FEATURES)).round(6)
    body = {
        "transactions": [
            {"transaction_id": tx_id, "features": row.tolist()}
            for tx_id, row in zip(ids, values, strict=True)
        ],
        "funding_edges": random_dag(ids, rng, 1.15),
    }
    return json.dumps(body).encode("utf-8")


def call(url: str, body: bytes) -> tuple[float, int]:
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            response.read()
            status = response.status
    except urllib.error.HTTPError as error:
        status = error.code
    return time.perf_counter() - start, status


def measure(
    url: str, body: bytes, requests: int, concurrency: int, warmup: int
) -> dict:
    for _ in range(warmup):
        call(url, body)
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(lambda _: call(url, body), range(requests)))
    wall = time.perf_counter() - start
    latencies = sorted(1000 * seconds for seconds, status in results if status == 200)
    errors = sum(status != 200 for _, status in results)
    quantiles = np.percentile(latencies, [50, 95, 99]) if latencies else [None] * 3
    return {
        "requests": requests,
        "concurrency": concurrency,
        "payload_bytes": len(body),
        "errors": errors,
        "p50_ms": round(float(quantiles[0]), 2),
        "p95_ms": round(float(quantiles[1]), 2),
        "p99_ms": round(float(quantiles[2]), 2),
        "mean_ms": round(statistics.fmean(latencies), 2),
        "throughput_rps": round(requests / wall, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--score-requests", type=int, default=2000)
    parser.add_argument("--score-nodes", type=int, default=64)
    parser.add_argument("--triage-requests", type=int, default=30)
    parser.add_argument("--triage-transactions", type=int, default=5000)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--triage-concurrency", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output")
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    report = {
        "host": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "python": platform.python_version(),
        },
        "v1_score": measure(
            f"{args.url}/v1/score",
            score_payload(rng, args.score_nodes),
            args.score_requests,
            args.concurrency,
            warmup=20,
        ),
        "v2_triage": measure(
            f"{args.url}/v2/triage",
            triage_payload(rng, args.triage_transactions),
            args.triage_requests,
            args.triage_concurrency,
            warmup=2,
        ),
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as stream:
            stream.write(text + "\n")


if __name__ == "__main__":
    main()
