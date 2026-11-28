# Serve the frozen models

The local API serves two scenarios with separate versioned endpoints.

- **`POST /v1/score` (S1, confirmation time).** This endpoint serves the legacy T0 XGBoost. The S1 alternatives did not justify replacing it on the registered criteria. The descriptive S1 refit scored 0.115198 mean step AP in test and the legacy scored 0.116532.
- **`POST /v2/triage` (S2, end-of-step batch).** This optional endpoint serves the five-seed S2 LightGBM. It ranks one completed step for review and explains the queue. It uses the completed step's graph and the anonymous variables, so every result is conditional on A1. It is never a real-time score. [S2 triage endpoint](#rank-a-completed-step-with-s2) [S1 development result](experiments/phase4-tuning.md#reduced-budget-decisions) · [Final comparison](experiments/phase5-final-evaluation.md) · [S2 batch scoring](scoring.md#s2-batch-triage-with-the-v2-ensemble)

Use the trusted legacy directory with the matching `model.joblib` and `manifest.json`. The service verifies the model checksum, predictor order and class order. S1 batch scoring and the service use the same confirmation-time ancestry and frozen legacy threshold.

## Run in Docker Desktop

Use Linux containers and run these commands from the repository root in PowerShell. Set `$modelRun` to your trusted copy of the frozen legacy directory.

```powershell
$modelRun = (Resolve-Path 'artifacts/models/model-4e919f2711a948c78cd080cb6f0e3417').Path
docker build --tag elliptic-fraud:local .
docker run --rm --read-only --publish 127.0.0.1:8000:8000 --mount "type=bind,source=$modelRun,target=/model,readonly" elliptic-fraud:local
```

Open `http://127.0.0.1:8000/docs` to explore the API, or send the request below from a second terminal. Ctrl+C stops the container. The image build context is limited to packaging metadata and Python source. The model is read from the runtime mount. GitHub Actions builds the image and checks HTTP inference using only a synthetic model and graph. [Docker build context](https://docs.docker.com/build/concepts/context/#dockerignore-files) · [Docker bind mounts](https://docs.docker.com/engine/storage/bind-mounts/)

If your network uses a private certificate authority for package downloads, provide its trusted PEM bundle at build time with `docker build --secret "id=pip_cert,src=C:\path\to\roots.pem" --tag elliptic-fraud:local .`. BuildKit makes the bundle available to pip during installation. [Docker build secrets](https://docs.docker.com/build/building/secrets/)

For a native run, set `$env:ELLIPTIC_MODEL_RUN = $modelRun` and run `python -m uvicorn elliptic_fraud.api:create_app --factory --host 127.0.0.1 --port 8000` in the installed development environment.

## Score a transaction

| Endpoint | Result |
| --- | --- |
| `GET /health` | Readiness and the loaded model's name and SHA-256. |
| `POST /v1/score` | Illicit-class score, frozen threshold, alert flag and model SHA-256. |
| `GET /docs` | Interactive OpenAPI documentation. |

Use decimal strings for transaction IDs so that leading zeros are retained. Supply unique nodes from the same Elliptic time-step graph, including the transaction being scored and all its observed incoming ancestors. Each directed funding edge connects two supplied nodes. The graph can include unrelated nodes or later outgoing edges, which do not affect the target's ancestry. The service validates structure and cycles. The caller supplies the observed graph context at confirmation time and is responsible for its completeness.

```powershell
$body = @{
    transaction_id = '0004'
    transactions = @('0001', '0002', '0003', '0004')
    funding_edges = @(
        @{ source_id = '0001'; target_id = '0003' }
        @{ source_id = '0002'; target_id = '0004' }
        @{ source_id = '0003'; target_id = '0004' }
    )
} | ConvertTo-Json -Depth 5
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/score -ContentType 'application/json' -Body $body
```

A transaction with no observed parents uses its own ID and an empty edge list. The request accepts up to 10,000 unique nodes and 25,000 edges. Invalid requests return HTTP 422. The score is uncalibrated. The API applies the frozen threshold immediately. Review ranking and the end-of-step capacity remain part of the batch scoring workflow. [Batch scoring guide](scoring.md)

## Rank a completed step with S2

Set `ELLIPTIC_TRIAGE_RUN` to a trusted frozen S2 ensemble directory to enable `POST /v2/triage`. The directory holds the ensemble `manifest.json` and one `seed-<n>` folder per member. At startup the service verifies every member's manifest and model checksum, the seed order, the round count and the feature contract, exactly as batch scoring does. Without the variable, `/v1/score` works as before and `/v2/triage` returns HTTP 503. `GET /health` adds `triage_model_sha256` when the ensemble is loaded.

```powershell
$triageRun = (Resolve-Path 'artifacts/experiments/phase5-final/frozen-<id>/s2_lgbm').Path
docker run --rm --read-only --tmpfs /tmp --publish 127.0.0.1:8000:8000 `
  --mount "type=bind,source=$modelRun,target=/model,readonly" `
  --mount "type=bind,source=$triageRun,target=/triage,readonly" `
  --env ELLIPTIC_TRIAGE_RUN=/triage elliptic-fraud:local
```

The root filesystem stays read-only. `--tmpfs /tmp` gives SHAP's plotting dependency the writable cache directory it needs for explanations (`MPLCONFIGDIR=/tmp/matplotlib` is set in the image). `/v1/score` never loads it.

```powershell
# Check which scenarios are loaded
Invoke-RestMethod http://127.0.0.1:8000/health
```

The request describes one complete step. Each transaction carries its decimal ID and the 165 anonymous release values in file order (`feature_001` to `feature_165`, without the time step). `funding_edges` lists the step's directed edges, and every edge must connect two supplied transactions. The service rebuilds the registered `T1b+T2+T3` predictors from that step alone. It scores with the mean probability of the five members, ranks with the same deterministic tie rule as batch scoring and returns the top `review_budget` transactions (default 50, at most 500). It also reports the frozen F4 threshold flag and, unless `explain` is `false`, the base value and five largest SHAP contributions for each queued transaction. Contributions are in mean member log-odds, the same units as the batch `review_queue.csv`. A request accepts up to 10,000 transactions and 30,000 edges. Invalid batches return HTTP 422.

| Response field | Meaning |
| --- | --- |
| `queue[].review_rank`, `risk_score` | Rank within the step and the ensemble's illicit-class probability. The score is uncalibrated. |
| `queue[].above_threshold` | Score at or above the frozen F4 threshold (secondary operating point). |
| `queue[].top_contributions` | Largest absolute SHAP contributions in mean member log-odds. The anonymous variables have no published meaning. |
| `scored`, `above_threshold` | Transactions scored in the step and how many reached the threshold. |
| `availability_assumption` | Always `conditional on A1`. |

An API test checks that `/v2/triage` reproduces the scores, ranks, threshold flags, base values and SHAP contributions of `elliptic-score` on the same synthetic step. Use the API for a step you are authorised to score. Never send holdout steps to reproduce published results, because the test ledger allows no further holdout access.

## Operate and observe

| Endpoint or header | Purpose |
| --- | --- |
| `GET /health` | Liveness and the loaded model fingerprints. Docker's health check uses it. |
| `GET /ready` | Readiness of each scenario: `s1_score` and `s2_triage`. |
| `GET /metrics` | Prometheus text exposition (hidden from the OpenAPI schema). |
| `X-Request-ID` | Echoed on every response. A plain caller value of up to 64 characters is kept. Otherwise the service generates one. |

| Metric | Labels | Meaning |
| --- | --- | --- |
| `elliptic_http_requests_total` | `route`, `method`, `status` | Requests by route template. Raw paths and payloads are never labels. |
| `elliptic_http_request_duration_seconds` | `route`, `method` | Latency histogram (5 ms to 30 s buckets). |
| `elliptic_model_scores` | `endpoint` | Distribution of returned illicit-class scores. A shift here is the first label-free operating signal. Read it with the [drift report](experiments/drift-monitoring.md), whose development calibration shows the score is not a reliable drift alarm on its own. |
| `elliptic_transactions_scored_total` | `endpoint` | Transactions scored, including every transaction in each triage step. |
| `elliptic_model_info` | `scenario`, `model_sha256` | Value 1 for each frozen model loaded at startup. |

Each request writes one JSON line to standard output with the event, request ID, method, route template, status and duration. Startup writes the loaded model fingerprints. Logs never contain transaction IDs, feature values or request bodies. A test checks this.

### Measured performance

`scripts/load_test.py` sends random synthetic payloads to a running service: a 64-node funding graph for `/v1/score` and a 5,000-transaction step with 165 random values each (about 9 MB of JSON) for `/v2/triage`. No Elliptic record is sent. The run below served the frozen legacy S1 model and the five-seed S2 ensemble natively with one Uvicorn worker on Windows 11, Python 3.12.14 and an Intel Core i7-1165G7 (4 cores, 8 threads). Numbers on other hardware or in Docker will differ.

| Endpoint | Concurrency | Requests | p50 | p95 | p99 | Throughput | Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `/v1/score` | 1 | 500 | 11.4 ms | 32.3 ms | 36.2 ms | 65.8 req/s | 0 |
| `/v1/score` | 8 | 2,000 | 73.7 ms | 112.8 ms | 171.6 ms | 101.3 req/s | 0 |
| `/v2/triage` (5,000 tx) | 1 | 10 | 3.57 s | 3.73 s | 3.74 s | 0.28 steps/s | 0 |
| `/v2/triage` (5,000 tx) | 2 | 30 | 5.78 s | 6.71 s | 7.23 s | 0.34 steps/s | 0 |

S1 scoring takes about 11 ms per request. With eight concurrent clients a single worker reaches about 100 requests per second, and the extra latency is queueing. S2 triage takes about 3.6 s for a full 5,000-transaction step. That covers JSON validation of 825,000 values, the per-step graph features, five LightGBM members and SHAP for the 50 queued rows. The queue is built once per completed step, so this is ample for end-of-step batch use. Real-time S1 traffic would scale with more Uvicorn workers or replicas.

```sh
python scripts/load_test.py --url http://127.0.0.1:8000 --output load-test.json
python scripts/load_test.py --score-requests 500 --concurrency 1 --triage-requests 10 --triage-concurrency 1
```

## Verify the container

With the project installed locally, run `python scripts/smoke_container.py elliptic-fraud:local` after building the image. The script creates a temporary synthetic model, mounts it read-only, waits for Docker to report the service healthy and compares an HTTP score to the same pipeline on the host. It removes the test container after a successful check or a failed startup.
