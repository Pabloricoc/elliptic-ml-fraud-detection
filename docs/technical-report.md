# What is the information worth, and when? Temporal triage of Bitcoin transactions on Elliptic

*Technical report. Every number comes from a linked report in this repository, and the test period was evaluated once under a pre-registration.*

## Summary

Anti-money-laundering teams review far fewer transactions than they could flag. On the Elliptic Bitcoin graph we asked how well a model can rank a step's transactions for a fixed review capacity, and how that depends on **when** the information becomes available. Using only the funding ancestry known at confirmation (S1), the best model reached a mean average precision (AP) per step of 0.117 on the held-out steps 40–49. Its top-50 review queue found fewer known illicit transactions than random review. Using the completed step's graph and the dataset's anonymous variables (S2), a five-seed LightGBM reached 0.446 (95% interval 0.24–0.66). Its queue found 98 known illicit transactions, 15 times the random expectation. S2 depends on the unverifiable assumption A1 that those variables are known at step close. Both scenarios collapsed after step 43, when a dark market closed. A pre-registered label-free drift detector did not flag that change, which is consistent with a shift in the illicit share rather than in the predictors.

## 1. Problem

The Elliptic release has 203,769 transactions in 49 time steps of about two weeks each, with 234,355 directed funding edges. Only 22.85% of transactions carry a label (4,545 illicit, 42,019 licit). The operational question is ranking, not classification. Each step, an analyst team can review a fixed number of transactions, here 50. We measure the illicit-class AP per step on known labels, the known illicit cases found by the top-50 queue against random review, and how many transactions tie at the queue cut-off. Unknown labels are never treated as licit. [Data guide](../data/README.md) · [Metric definitions](evaluation.md)

## 2. When is information available?

The original project used four confirmation-time ancestry counts and excluded all 165 anonymous columns. Their availability is unverified: the 72 aggregated columns include neighbours one hop forward, so they partly describe later spending. An audit found a mismatch. The review queue is formed at the **end** of each step, but the features were restricted to the **confirmation** instant. We therefore separated two scenarios with versioned feature contracts:

- **S1, at confirmation:** incoming ancestry only, served per transaction by `/v1/score`.
- **S2, at step close:** the completed step's graph structure plus the anonymous local and aggregated columns, served per step by `/v2/triage`. This rests on **A1**, the assumption that the anonymous values are observable by step close. A1 cannot be verified on the public release, so every S2 number is labelled conditional on A1.

Each step's graph is disjoint, so no feature crosses steps. Every feature tier has invariance tests: adding descendants never changes an S1 feature, and adding later steps never changes an earlier step. [Feature contracts](feature-sets.md)

## 3. Protocol

- **Development (steps 1–39):** four expanding walk-forward folds (validate on 20–24, 25–29, 30–34 and 35–39), with early stopping only on the last three training steps of each fold.
- **Decision rule:** a candidate must improve AP in at least three of four folds by more than one paired standard error. It must not lower labelled precision at 50 or raise cut-off ties. Within one SE the simpler model wins. The original rule had an asymmetric tie gate. It was found and corrected using development data only, and both versions are published.
- **Test (steps 40–49):** shortlist, refit rule, thresholds, bootstrap and interpretation were committed and approved before the single evaluation. A ledger records every access to the test period, including earlier exposures and filter-only reads. [Pre-registration](experiments/preregistration.md) · [Ledger](experiments/test-ledger.md)

## 4. Development results

| Scenario · features | Model | Mean step AP (development) |
| --- | --- | ---: |
| S1 · T0 ancestry (4) | XGBoost | 0.217 |
| S1 · T1 extended ancestry (7) | XGBoost | 0.208 |
| S2 · T1b completed-step structure (4) | Random Forest | 0.214 |
| S2 · T2 anonymous local (93) | Random Forest | 0.919 |
| S2 · T1b+T2+T3 (169) | Random Forest | 0.924 |
| S2 · T1b+T2+T3 (169) | LightGBM, five seeds, tuned | 0.935 |

The anonymous variables carry almost all the signal. Graph structure alone is no better than ancestry. Parent aggregates of the local variables (374 more columns) did not improve on the 169-column set within one SE. A bounded Optuna search used 4 trials per tier and family, a declared deviation from the planned budget. Tuning improved on the Random Forest by about 0.011 AP. Seed averaging removed almost all cut-off ties. A two-step label embargo lowered the tuned model to 0.905, so recent labels matter. [Phase 3](experiments/phase3-ablation.md) · [Phase 4](experiments/phase4-tuning.md)

**Negative result for S1.** No tuned XGBoost or LightGBM on T0 or T1 beat the legacy model (best 0.2168 against 0.2174). None met the tie requirement either: the best had at most five ties at the cut-off in only 5 of 20 steps. With four integer-like predictors, scores are coarse, so hundreds of transactions tie at the queue cut-off. The legacy model therefore stays in the API.

## 5. Test results (steps 40–49, single evaluation)

| Arm | Mean step AP (95% CI) | Top-50 known illicit hits | vs random | Cut-off ties |
| --- | ---: | ---: | ---: | ---: |
| S1 legacy XGBoost (deployed) | 0.117 (0.062–0.172) | 5 | 0.77× | 688 |
| S1 T0 XGBoost refit on 1–39 | 0.115 (0.060–0.171) | 4 | 0.61× | 369 |
| S2 Random Forest | 0.403 (0.194–0.628) | 81 | 12.4× | 3.3 |
| S2 LightGBM, five seeds | **0.446 (0.241–0.662)** | **98** | **15.0×** | **1** |

Both primary contrasts favour S2 LightGBM. It beats the Random Forest on the same features by +0.043 (0.008 to 0.086), and the legacy model by +0.329 (0.166 to 0.501). The S1 model refit on the same steps 1–39 does no better than the legacy model. The S2 gain therefore comes from information, not from more training data. At its frozen development threshold, S2 reached 0.967 precision and 0.561 recall on known labels. [Final evaluation](experiments/phase5-final-evaluation.md)

## 6. Step 43 and label-free monitoring

S2 mean step AP was 0.881 in steps 40–42 and 0.259 in steps 43–49. In 43–47 the known illicit share fell to between 0.3% and 2.6%, after a dark-market closure the original Elliptic paper also identifies. A production queue needs a warning before labels arrive. We calibrated a population-stability detector on development steps 20–39, using a reference rebuilt without each reference step, and pre-registered its limits. It raised no alarm in steps 40–49. The predictors stayed within normal development variation while the illicit share changed. Calibration also showed that one S2 predictor, the weak component size, equals the number of transactions in a step and acts as a step identifier, so it was excluded from the alarms. [Drift report](experiments/drift-monitoring.md)

## 7. Engineering

The pipeline validates the raw CSVs, fingerprints data, code, models and environment, and publishes every run atomically. Batch scoring and both API endpoints share the same feature builders and frozen artifacts. Tests check that the API and batch outputs match, including SHAP contributions that reconstruct the ensemble's mean log-odds. The service exposes Prometheus metrics, a readiness probe and JSON request logs without transaction content. It runs in a read-only Docker image tested in CI on Ubuntu and Windows. On a 4-core laptop CPU, S1 takes about 11 ms per request and S2 about 3.6 s per 5,000-transaction step. [Serving](serving.md) · [Scoring](scoring.md) · [Model card](model-card.md)

## 8. Limitations

- A1 is unverified, and every S2 conclusion depends on it.
- Labels are partial and non-random. About 80% of S2 queue slots are unlabelled, so overall queue precision is unknown.
- The test period was exposed before the final evaluation. Ten step blocks give wide intervals, and conclusions are limited to this period.
- The release is a retrospective subgraph with unknown label dates, so a live deployment would need an auditable feed and measured label delays.
- No graph neural network was trained. The ablation shows little value from structure, but the incremental value of a GNN remains unmeasured.

## 9. Lessons

1. **Decide when each feature is available before choosing the model.** One audit question (when is a feature known?) changed the result more than any model choice.
2. **Measure the operational queue against random.** The original queue looked plausible and did worse than random. Ties at the cut-off hid it.
3. **Freeze decisions before looking.** Pre-registration and a ledger made a single test evaluation credible, and made negative results publishable.
4. **Expect regime change.** A strong development score (0.935) fell to 0.259 after step 43. Predictor drift alone did not see it, and label feedback has to close the loop.
