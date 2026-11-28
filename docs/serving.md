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

## Verify the container

With the project installed locally, run `python scripts/smoke_container.py elliptic-fraud:local` after building the image. The script creates a temporary synthetic model, mounts it read-only, waits for Docker to report the service healthy and compares an HTTP score to the same pipeline on the host. It removes the test container after a successful check or a failed startup.
