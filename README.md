![Elliptic ML Fraud Detection](docs/assets/elliptic-banner.svg)

[![Quality checks on main](https://github.com/Pabloricoc/elliptic-ml-fraud-detection/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Pabloricoc/elliptic-ml-fraud-detection/actions/workflows/ci.yml)
[![Python 3.11 and 3.12](docs/assets/python-versions.svg)](#reproduce-the-pipeline)

# What information is available, when, and what is it worth?

Elliptic ML Fraud Detection compares Bitcoin transaction scoring **at confirmation (S1)** with **batch triage at the end of a step (S2)**. S1 uses observed incoming ancestry. S2 adds completed-step graph features and the release's anonymous variables.

> **S2 is batch-only and conditional on A1**, the unverified assumption that the anonymous values are available by step close. It is served as end-of-step triage (`/v2/triage`), never as a real-time score. **The real-time endpoint serves the legacy S1 XGBoost**, because the evaluated S1 alternatives failed to beat it. [S1 model-selection result](docs/experiments/phase4-tuning.md#reduced-budget-decisions) · [Registered test result](docs/experiments/phase5-final-evaluation.md)

**Read the whole story:** [Technical report](docs/technical-report.md) · [Model card](docs/model-card.md)

## One pre-registered test evaluation

All four frozen arms were evaluated together on steps 40–49. The table compares the deployed S1 model with the primary S2 candidate, a five-seed LightGBM.

| Test result | S1 legacy XGBoost | S2 LightGBM, conditional on A1 |
| --- | ---: | ---: |
| Mean AP per step | **0.117** | **0.446** (95% CI 0.24–0.66) |
| Known illicit hits at 50 reviews per step | **5** | **98**, about **15×** the uniform random expectation |
| ROC-AUC on known labels | **0.63** | **0.93** |

S2 LightGBM also had a positive paired AP interval against the untuned S2 Random Forest on the same feature contract. The report includes both primary contrasts, the descriptive S1 refit contrast and the results for all four arms. The queue counts known illicit hits across all eligible rows. Unknown outcomes leave overall queue precision unobserved. [Final test tables and paired intervals](docs/experiments/phase5-final-evaluation.md)

![Known illicit top-50 hits by test step for all four arms, with the uniform random expectation.](docs/assets/queue-vs-random.png)

## Where the test gain weakened

- **Step 43 marked a sharp drop.** S2 LightGBM mean step AP fell from **0.88 on steps 40–42** to **0.26 on steps 43–49**. The split is descriptive. [Step-43 test split](docs/experiments/phase5-final-evaluation.md#descriptive-split-at-step-43)
- **Timing mattered in development.** A matched two-step embargo reduced the 169-column LightGBM's development AP from **0.935 to 0.905**. [Registered limitations](docs/experiments/phase5-final-evaluation.md#interpretation-and-limitations)
- **The test had prior exposure.** This was the single evaluation under the approved protocol on a previously observed holdout. The ledger records the earlier legacy evaluation, replay and re-measurement. [Holdout ledger](docs/experiments/test-ledger.md)
- **Labels and graph coverage are incomplete.** The release is a retrospective subgraph and label maturity dates are unavailable. Serving scores and review hits describe the observed graph and known outcomes. [Evaluation and data limits](docs/evaluation.md)

![Per-step test AP for all four frozen arms, with steps 43–49 shaded to show the later period.](docs/assets/test-step-ap.png)

## Monitoring without labels

Labels arrive late in fraud work, so a deployed queue needs a drift signal that works without them. A population-stability detector compares each completed step with development steps 30–39. Its alarm limits came from development steps 20–39 and were pre-registered before steps 40–49 were read. **It raised no alarm in steps 40–49, including after step 43.** The predictors stayed within normal development variation while the known illicit share collapsed. This points to a shift in the illicit share (prior shift) that predictor drift cannot see. The negative result stands as registered. [Drift report](docs/experiments/drift-monitoring.md) · [Pre-registration](docs/experiments/drift-preregistration.md)

![Median predictor PSI and top-feature median PSI by test step stayed below their frozen limits, while known illicit prevalence fell after step 42.](docs/assets/drift-by-step.png)

## How the experiment was run

Compare feature tiers and model families with [walk-forward folds](docs/evaluation.md#predictive-evaluation-protocol) on steps 1–39. Use the [tier ablation](docs/experiments/phase3-ablation.md) and [tuning review](docs/experiments/phase4-tuning.md) to select candidates on development. Then [pre-register](docs/experiments/preregistration.md) the shortlist, thresholds and bootstrap, freeze the models and run [one shared test evaluation](docs/experiments/phase5-final-evaluation.md) on steps 40–49. Record access in the [test ledger](docs/experiments/test-ledger.md).

### Feature ablation on development

The largest measured gain came from the anonymous variables. Expanding ancestry and adding more graph-derived aggregates changed AP much less. Phase 6 (GNN) is outside scope based on the observed gains and feature-availability limits. The ablation measures these feature sets and leaves the incremental value of a GNN unmeasured. [Evidence and scope decision](docs/evaluation.md#why-phase-6-is-outside-scope)

| Scenario and feature tier | Model | Development mean step AP | Descriptive 95% interval |
| --- | --- | ---: | --- |
| S1 · T0 ancestry | XGBoost | 0.217 | 0.175–0.261 |
| S1 · T1 extended ancestry | XGBoost | 0.208 | 0.167–0.251 |
| S2 · T1b completed-step structure | Random Forest | 0.214 | 0.173–0.265 |
| S2 · T2 anonymous local variables | Random Forest | 0.919 | 0.860–0.968 |
| S2 · T1b+T2+T3, including released aggregates | Random Forest | 0.924 | 0.867–0.972 |

The intervals resample complete validation steps within each fold. All S2 development rows are conditional on A1. [Figure inputs and interval method](docs/assets/README.md) · [Development step AP](docs/assets/development-step-ap.png) · [Test cutoff ties](docs/assets/cutoff-ties.png)

![Development mean step AP and 95% intervals for all nominal feature tiers, comparing XGBoost and Random Forest.](docs/assets/tier-ablation.png)

## Architecture

```mermaid
flowchart LR
    D["Validated Elliptic graph"] --> S1["S1 · incoming ancestry at confirmation"]
    D --> S2["S2 · completed-step features under A1"]
    S1 --> API["Legacy T0 XGBoost · FastAPI / Docker"]
    S2 --> B["Frozen v2 LightGBM ensemble · batch scoring"]
    B --> Q["Capacity-limited review queue"]
    S1 --> E["Chronological evaluation"]
    S2 --> E
    E --> M["Local aggregate reports · MLflow"]
```

## Reproduce the pipeline

Use Python 3.11 or 3.12 from the repository root.

| Environment | Create and activate a virtual environment |
| --- | --- |
| Windows PowerShell | `py -3.11 -m venv .venv` then `.\.venv\Scripts\Activate.ps1` |
| Linux or macOS | `python3.11 -m venv .venv` then `. .venv/bin/activate` |

```sh
python -m pip install -c constraints-dev.txt -e ".[dev]"
python -m ruff check .
python -m ruff format --check .
python -m pytest
python docs/assets/build_figures.py
```

The checks use synthetic data. The figure command uses the published aggregates and runs without the dataset or fitted model files. Development experiments use the verified development export. The saved report and ledger record the completed test evaluation. [Evaluation workflow](docs/evaluation.md) · [Rebuild figures](docs/assets/README.md)

### Score a completed batch

The S2 v2 scorer combines the saved members' probabilities and ranks all eligible transactions within each completed step. Use a trusted local ensemble and a separate authorised batch. [S2 input contract, command and outputs](docs/scoring.md#s2-batch-triage-with-the-v2-ensemble)

### Serve the model

Run the local Docker or FastAPI service. `POST /v1/score` serves the legacy S1 model at confirmation. The optional `POST /v2/triage` ranks one completed step with the S2 ensemble and returns the review queue with SHAP contributions, conditional on A1. Swagger UI is at `http://127.0.0.1:8000/docs`. The service exposes Prometheus metrics at `/metrics`, a readiness probe at `/ready`, and JSON request logs with an `X-Request-ID`. The logs never contain transaction data. On a 4-core laptop CPU, S1 scoring takes about 11 ms per request. S2 triage of a 5,000-transaction step takes about 3.6 s. [Serving guide](docs/serving.md) · [S2 triage endpoint](docs/serving.md#rank-a-completed-step-with-s2) · [Measured performance](docs/serving.md#measured-performance)

## Dataset and repository

The original Elliptic release describes Bitcoin transactions and their observed funding edges. Known illicit and licit labels enter supervised metrics. Unlabelled transactions can provide graph context and enter the review queue. Keep the CSVs, fitted models, transaction-level scores and MLflow stores in ignored local directories. The code is licensed under **MIT**. The dataset retains its separate **CC BY-NC-ND 4.0** licence. [Code licence](LICENSE) · [Dataset guide and licence](data/README.md#licence-and-provenance)

| Path | Contents |
| --- | --- |
| [`src/elliptic_fraud/`](src/elliptic_fraud) | Validation, feature contracts, modelling, scoring, tracking and inference |
| [`tests/`](tests) | Synthetic regression tests |
| [`docs/`](docs) | Protocol, results, guides and figure provenance |
| [`.github/workflows/ci.yml`](.github/workflows/ci.yml) | Quality checks on Ubuntu, Windows and Docker |
