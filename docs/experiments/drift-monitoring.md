# Label-free drift monitoring

This report applies the detector frozen in the [drift pre-registration](drift-preregistration.md) to steps 40–49. The detector uses no labels, and it selects no model, threshold or feature. The replay ran once from the pre-registration commit `cf650bc16ce3d2858c6663207b66d729b21e1a7b` and started at 2026-11-28T18:42:31+01:00. It read the transaction feature and edge files of the original release and the S2 scores archived by the single Phase 5 evaluation, and never opened the class file. The access is recorded in the [test ledger](test-ledger.md). All S2 quantities are conditional on A1.

![Median predictor PSI and top-feature median PSI by test step against their frozen limits, with known illicit prevalence below for context.](../assets/drift-by-step.png)

## Frozen limits

Both limits are the 95th percentile of 20 development calibration values (steps 20–39). A step raises an alarm when either channel is strictly above its limit.

| Signal | Alarm limit |
| --- | --- |
| Median predictor PSI | 0.06390757668009368 |
| Top-feature median PSI | 0.20338057611505914 |

## Retrospective signals by step

Score PSI and the component-size PSI are descriptive and never raise an alarm (see the pre-registration). Known illicit prevalence comes from the [Phase 5 report](phase5-final-evaluation.md) and was added after the replay as context only.

| Step | Transactions | Edges | Median predictor PSI | Top-feature median PSI | Alarm | Score PSI | Component size PSI | Share at F4 threshold | Known illicit prevalence |
| ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 40 | 4481 | 5246 | 0.0348 | 0.0742 | No | 0.1010 | 12.82 | 0.0585 | 0.092486 |
| 41 | 5342 | 6093 | 0.0184 | 0.0820 | No | 0.0682 | 12.04 | 0.0726 | 0.102473 |
| 42 | 7140 | 8493 | 0.0153 | 0.1015 | No | 0.0552 | 10.98 | 0.0661 | 0.110956 |
| 43 | 5063 | 5950 | 0.0523 | 0.1035 | No | 0.2739 | 12.04 | 0.0278 | 0.017518 |
| 44 | 4975 | 5551 | 0.0174 | 0.0534 | No | 0.1612 | 12.04 | 0.0418 | 0.015085 |
| 45 | 5598 | 6673 | 0.0283 | 0.1127 | No | 0.0598 | 11.47 | 0.0363 | 0.004095 |
| 46 | 3519 | 3866 | 0.0336 | 0.1464 | No | 0.1166 | 12.82 | 0.0483 | 0.002809 |
| 47 | 5121 | 5748 | 0.0204 | 0.1458 | No | 0.0724 | 12.04 | 0.0351 | 0.026005 |
| 48 | 2954 | 3284 | 0.0301 | 0.1341 | No | 0.2813 | 13.11 | 0.0410 | 0.076433 |
| 49 | 2454 | 2587 | 0.0389 | 0.1391 | No | 0.5588 | 13.42 | 0.0509 | 0.117647 |

## Outcome

**No step from 40 to 49 raised an alarm.** The first alarm step is undefined, with 0 alarmed steps in 40–42 and 0 in 43–49. Under the pre-specified interpretation this is a valid negative result. The predictors of steps 43–49 stayed within the step-to-step variation seen in development, while the known illicit share fell from about 10% to between 0.3% and 2.6% in steps 43–47. The evidence is consistent with a change in the illicit share without a matching change in the predictors (prior shift). Predictor drift cannot detect that by design.

Step 43 had the largest median predictor PSI of the replay (0.0523), still below its limit of 0.0639. In development, step 33 exceeded both limits, so the detector does respond to unusual steps.

## Exploratory (not pre-registered)

These observations come after the replay and are descriptive. They did not change the detector and are not claims of detection.

- The share of S2 scores at or above the frozen F4 threshold averaged 0.066 in steps 40–42 and 0.040 in steps 43–49. A monitor on the predicted positive share might track a prior shift better than predictor PSI. Evaluating that would need a new pre-registered detector and data that has not been seen. The reference scores here are in-sample, so this monitor could not be calibrated on development.
- Score PSI was highest in steps 48 and 49 (0.28 and 0.56), when the known illicit share returned towards 8–12%. It is descriptive for the reason above.

## Implication for the S2 model

Development calibration showed that `weak_component_size` is constant within each step. Each Elliptic step is close to a single connected component, so the predictor equals the number of transactions in the step and acts as a step identifier. The S2 model ranks it eighth by mean absolute SHAP on the reference steps. Within a step the value is shared by every transaction, so it cannot reorder that step's review queue. It can still shift scores between steps and carries a risk of learning step-specific prevalence from only 39 training steps. The Phase 3 ablation added T1b (which includes this predictor) to T2 for a small gain. Removing it would be a development-only follow-up. The test period is already used, so any effect on test results cannot be measured without new data.

## Reproduce

From a clean checkout of the pre-registration commit with the local Phase 5 artifacts:

```sh
elliptic-monitor calibrate --model-run artifacts/experiments/phase5-final/frozen-3716ebddbff64811a5fce150b45c7e9f/s2_lgbm
```

Calibration reads only the development export and reproduces the reference digest in the pre-registration. The replay command refuses a second run once its receipt exists. For a new completed batch outside this release, `elliptic-monitor apply --reference <reference.json> --model-run <ensemble> --data-dir <batch> --first-step <a> --last-step <b>` applies the same frozen limits.

Local aggregate artifacts: `artifacts/experiments/drift-monitoring/monitor-5a724abaf76c4177bbb2a39e3f20b1fc/monitoring.json` (SHA-256 `b7b428d5829da3d07c45c2db2241631ef70f6b1a0ba0dac8595620199469f366`) and the access receipt `label-free-attempt.json` (SHA-256 `961af66a8bf06c570adad07ab21bdef1dd892afc3ff16e0a8d22e87eb47ed3fe`).
