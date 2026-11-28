# Release v2.0.0

`v2.0.0` is the completed portfolio release. The earlier `v1.0.0` release (26 November 2026, commit `9248c37`) remains as the record of the original baseline: four ancestry features and test AP 0.088. Published tags are never moved. The `v2.0.0` tag marks the reviewed code and documentation on `main` after GitHub Actions succeeds on that commit. The Python distribution version in [`pyproject.toml`](../pyproject.toml) is `2.0.0`, which matches the API version. GitHub supplies the tagged source archives. Fitted models, scores and data stay local, because the dataset licence (CC BY-NC-ND 4.0) restricts redistributing derived works. [Dataset licence and provenance](../data/README.md#licence-and-provenance)

## Release checklist

- [x] Code licensed under MIT. Dataset terms are recorded separately.
- [x] Registered test evaluation, drift replay and model card published.
- [ ] CI passes on the merge commit of this release preparation.
- [ ] Tag `v2.0.0` at that commit and publish the release notes below.

## Release notes

**Elliptic ML Fraud Detection v2.0.0**

Compared with `v1.0.0`, this release replaces the baseline queue with a pre-registered evaluation of two scoring scenarios, adds S2 triage, drift monitoring and service observability, and documents the whole study.

This release ranks Bitcoin transactions for anti-money-laundering review on the Elliptic graph. It asks what the information is worth, and when it becomes available. It separates confirmation-time scoring (S1) from end-of-step batch triage (S2). Every S2 result is conditional on A1, the unverified assumption that the release's anonymous values are known when the step closes.

Results on the held-out steps 40–49 come from one pre-registered evaluation:

| | S1 legacy XGBoost | S2 LightGBM, five seeds |
| --- | ---: | ---: |
| Mean AP per step (95% CI) | 0.117 (0.062–0.172) | **0.446** (0.241–0.662) |
| Known illicit found by 50 reviews per step (of 636) | 5 | **98**, 15× random |
| ROC-AUC on known labels | 0.63 | 0.93 |

S2 LightGBM beat the untuned S2 Random Forest by +0.043 mean step AP (95% CI 0.008 to 0.086). No S1 alternative beat the legacy model. Performance collapsed after step 43 (S2 AP 0.881 in steps 40–42 against 0.259 in steps 43–49), and a pre-registered label-free drift detector raised no alarm. Both are reported as limitations. [Final evaluation](experiments/phase5-final-evaluation.md) · [Drift report](experiments/drift-monitoring.md)

What the release contains:

- **Evaluation:** walk-forward development folds, a feature-tier ablation, a bounded Optuna search, a pre-registration and a holdout access ledger.
- **Serving:** `POST /v1/score` (S1, per transaction) and `POST /v2/triage` (S2, one completed step, with SHAP for the review queue) in a read-only Docker image.
- **Operations:** Prometheus metrics, JSON request logs with request IDs, `/ready`, and measured latency of about 11 ms per S1 request and 3.6 s per 5,000-transaction S2 step on a 4-core laptop CPU.
- **Documentation:** [technical report](technical-report.md), [model card](model-card.md), [evaluation protocol](evaluation.md), [serving guide](serving.md).

Known issue: `elliptic-track` imports S1 batch summaries into MLflow but not S2 ensemble summaries, whose reconstruction field has a different name.

Start with the [README](../README.md#reproduce-the-pipeline).
