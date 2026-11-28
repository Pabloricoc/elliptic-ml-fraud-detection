# Batch scoring and experiment tracking

The batch scorer accepts trusted saved models and complete, authorised Elliptic-format steps. It uses the feature order, positive class, threshold, ranking seed and review capacity of the saved run. S1 uses the original confirmation-time ancestry. S2 ranks a completed step and is conditional on A1. [Feature contracts](feature-sets.md)

## S2 batch triage with the v2 ensemble

Use the saved `s2_lgbm` directory from Phase 5. Its top-level `manifest.json` binds the ordered seed directories `seed-42` through `seed-46`. Each seed directory contains its own version 2 manifest and `model.joblib`. The batch scorer checks the descriptor, member and manifest digests, predictor order and class order before inference. Each member supplies a positive-class probability and the final score is their arithmetic mean. [Frozen models and evaluation](experiments/phase5-final-evaluation.md#frozen-arms)

Supply a separate authorised input directory containing complete steps from a closed batch. Use the original headerless transaction CSV layout with the transaction ID, time step and all 165 anonymous variables in release order. Include the directed edge CSV. A class file is optional and stays outside the scoring path. The scorer uses the registered `T1b+T2+T3 v1` contract, combining completed-step structure, anonymous local variables and supplied aggregates. A1 governs the availability of those variables.

```sh
python -m pip install -c constraints-dev.txt -e ".[lightgbm]"
elliptic-score --model-run "artifacts/experiments/phase5-final/<frozen-run>/s2_lgbm" --data-dir "data/processed/approved-batch" --output-dir "artifacts/experiments/s2-batch" --first-step 1 --last-step 1
```

Replace `<frozen-run>` with the trusted local run directory and set both inclusive bounds to the steps in your authorised batch. The example scores one completed step. The archived test report is the reference for the registered evaluation. [Holdout access ledger](experiments/test-ledger.md)

The ensemble writes `scores.csv`, the top-50-per-step `review_queue.csv`, `summary.json` and `shap_importance.png`. The summary records aggregate counts, member seeds, feature contract, A1, threshold and input hashes. Both CSVs contain individual records and belong in ignored local storage. The score is uncalibrated. The diagnostic threshold and capacity-limited ranking are separate rules.

TreeSHAP explains each member in its native log-odds. The scorer averages the signed contributions feature by feature and averages the base values across the five members. `review_queue.csv` includes `base_log_odds` and the averaged `shap_` contributions. Their sum reconstructs the **mean of the members' log-odds**. The ranking score is the **mean of the members' probabilities**. Because the sigmoid is nonlinear, applying it to the reconstructed mean log-odds generally gives a different value from the ranking score.

`summary.json` records `explanation_target=mean_member_log_odds` and `max_mean_log_odds_reconstruction_error`, the maximum absolute residual against the mean native raw margin across the batch. It also records the mean absolute averaged contribution for every feature. `shap_importance.png` displays the 15 largest of these values in log-odds.

## Legacy S1 inputs and scoring time

Pass a trusted local training directory with its original `model.joblib` and `manifest.json`. The loader verifies the model checksum before deserialising it and checks the saved feature order and class order. A checksum identifies the bytes. Use a model that you trained or whose source you trust.

Point `--data-dir` at the directory containing the headerless transaction feature CSV and directed edge CSV. S1 reads the IDs and time steps from the first file and the funding edges from the second. It validates row widths, unique node IDs, edge endpoints and time-step boundaries. The class CSV is optional. S1 uses the graph context available at confirmation.

The default window is the model's recorded test period. Use `--first-step` and `--last-step` to replay a different inclusive range in the original 49-step release. Supply complete steps so that the observed ancestors of each transaction are available. Scores use the four confirmation-time predictors from training. The queue is formed at the end of each step.

## Read a legacy S1 scoring run

The command prints a new directory under `artifacts/scores/`. Each successful run contains the following outputs.

| File | How to use it |
| --- | --- |
| `scores.csv` | All eligible transaction IDs, time steps, illicit-class scores, ranks and decision flags. A score at or above the frozen threshold sets `above_threshold`. A rank within the per-step review budget sets `in_review_queue`. The score is an uncalibrated model output. |
| `review_queue.csv` | The selected transactions in review order, their four observed feature values, the SHAP base value and one signed SHAP contribution per feature. |
| `summary.json` | Aggregate counts, model and input fingerprints, scoring code and environment, numeric global SHAP values and the maximum score reconstruction error. |
| `shap_importance.png` | Mean absolute SHAP contribution of each feature across **all** scored transactions in this window. |

The decision flags preserve the original comparisons. To re-read exact scores and string IDs in pandas, use `pd.read_csv(path, dtype={"tx_id": "string"}, float_precision="round_trip")`. The phase 2 deterministic tie rule orders equal scores by a hash of the seed and transaction ID.

For XGBoost, TreeSHAP uses the fitted trees' training path weights. For logistic regression, independent linear SHAP uses the labelled training mean as its reference (zero after the fitted scaler). Each local contribution is measured in log-odds. A positive value raises the score relative to the base value. Applying the logistic sigmoid to the base plus all four contributions reconstructs the score within an absolute tolerance of `0.000002`. The pipeline checks this for every row before writing a run. Explanations describe the model's decision and carry the same limitations as the sampled graph and its partial labels. [TreeExplainer](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html) · [LinearExplainer](https://shap.readthedocs.io/en/latest/generated/shap.LinearExplainer.html)

## Inspect the experiment in MLflow

`elliptic-track --model-run <directory>` imports a completed training comparison. Add `--score-run <directory>` to include the aggregate batch results. The tracker checks that both directories refer to the same training manifest and model. It logs both candidates' validation AP, the selected model's operating point, original test metrics, queue counts and, when available, the batch SHAP importance. The training manifest artifact holds the feature definitions, label policy, hyperparameters and dependency versions.

The legacy store is `artifacts/tracking/mlflow.db`, with local aggregate artifacts next to it. Reimporting identical legacy reports returns the existing finished run ID. Use `--tracking-dir` to choose another local store. The completed Phase 5 aggregates are in the separate local store `artifacts/experiments/phase5-final/tracking/mlflow.db`. To browse them, run `mlflow server --backend-store-uri sqlite:///artifacts/experiments/phase5-final/tracking/mlflow.db --host 127.0.0.1 --port 5000` from the project root and open `http://127.0.0.1:5000`. Stop the local server with Ctrl+C. [MLflow backend stores](https://mlflow.org/docs/latest/self-hosting/architecture/backend-store/)

The score table and review queue contain transaction-level records. Keep both files in local, Git-ignored storage. The tracker copies only the training manifest, aggregate training metrics, optional batch summary and aggregate SHAP plot. A replay of the Phase 2 test window uses the same observations and provides no additional independent performance measurement.

## Recorded replay

The saved Phase 2 XGBoost pipeline scored 46,647 transactions from steps 40–49. The validation threshold flagged 19,036. The capacity rule selected 500, with 50 in each step. The largest mean absolute SHAP contribution across the batch came from the number of distinct observed funding transactions (0.491 log-odds), followed by observed ancestor depth (0.134). The maximum absolute difference between the model score and the score reconstructed from SHAP was below 0.00000013. [Original experiment and dataset fingerprint](evaluation.md#recorded-local-result)
