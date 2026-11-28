# Label-free drift monitoring pre-registration

This document freezes the drift detector, its reference and its alarm limits before any drift signal is computed on steps 40–49. The detector uses no labels. It selects no model, threshold or feature, and the deployed models and published Phase 5 results stay unchanged. All S2 quantities are conditional on A1.

## Frozen inputs

| Item | Frozen value |
| --- | --- |
| Detector implementation | Commit `e658b5e773c8622b9e55e68b53f6027455ec6574` (`src/elliptic_fraud/monitoring.py`) |
| Monitored model | S2 LightGBM five-seed average, model SHA-256 `a7c6508b2955f47fcdb9c7ade556eb4f2d8779149397e81fcb4e421361b8320c` |
| Feature contract | `T1b+T2+T3` v1, 169 predictors |
| Development export | Frame SHA-256 `680aa81f91bfb708de8d8ea01f5eb260e723a0cd59cb7b71cd304526b90c6ca8` |
| Reference artifact | `reference.json` SHA-256 `441e7a1eeb16a75b37a1dd23a31b56275731b4b86d5c7895d4106be98dc9c670`, config `5479f8a0c279c6a5d9a181a6caf4cdba5270713ad442d2ff256dbb5b9f8e1822` |

## Signals

For each complete step, the detector compares the step with a reference distribution using the population stability index:

PSI = Σ (q − p) · ln(q / p)

Here p and q are the reference and step shares in each bin. The bins are the deciles of the reference with duplicate cut points merged and open-ended tails. A constant reference uses the three bins below, at and above its value. Shares are floored at 10⁻⁶ and renormalised.

- **Median predictor PSI (alarm channel).** Median PSI across the monitored predictors.
- **Top-feature median PSI (alarm channel).** Median PSI across the ten monitored predictors with the largest mean absolute SHAP contribution on the reference steps: `feature_053`, `feature_055`, `feature_003`, `feature_002`, `feature_058`, `feature_163`, `feature_089`, `feature_065`, `feature_059` and `feature_090`.
- **Score PSI (descriptive only).** The S2 model was fitted on steps 1–39, so its reference scores are in-sample. A new step's scores would look shifted against them even without drift, so score PSI never raises an alarm.
- **Step-level predictors (descriptive only).** A predictor that is constant within every reference step takes a new value in each new step and always reaches the maximum PSI. In the reference this applies to `weak_component_size`, because each Elliptic step is close to a single connected component. It is reported but excluded from both alarm channels.
- **Descriptive context.** Mean score, share of scores at or above the frozen F4 threshold `0.800860653329169`, transaction count and edge count per step.

## Reference and alarm limits

The reference pools development steps 30–39. Calibration uses development steps 20–39 only. Steps 20–29 are compared with the full reference. Each reference step is compared with the reference rebuilt without it, so no calibration value compares a step with itself. Each limit is the 95th percentile (linear interpolation) of the 20 calibration values.

| Signal | Alarm limit | Development steps above the limit |
| --- | ---: | ---: |
| Median predictor PSI | 0.06390757668009368 | 1/20 (step 33) |
| Top-feature median PSI | 0.20338057611505914 | 1/20 (step 33) |

A step raises an alarm when either channel is strictly above its limit. The expected false-alarm rate is about 5% per channel on development steps, with only 20 calibration values to estimate it.

## Replay on steps 40–49

After this document is committed, run `elliptic-monitor replay-phase5` once from this exact commit. The command reads only the transaction feature and edge files of the original release and the S2 scores archived by the single Phase 5 evaluation. It never opens the class file. It records the access in a receipt and refuses a second run. Record the access in the [test ledger](test-ledger.md) as label-free drift monitoring, exploratory, with no model or threshold selection.

Report, for every step from 40 to 49, both alarm channels, the score PSI, the step-level PSI and the descriptive context. Then report the first step with an alarm and the number of alarmed steps in 40–42 and in 43–49. Known illicit prevalence per step from the [Phase 5 report](phase5-final-evaluation.md) is added afterwards as context only. It plays no part in the detector.

## Pre-specified interpretation

- An alarm in at least one of steps 43–45, with no alarm in steps 40–42, means the detector flagged the regime change within three steps without labels.
- Alarms throughout steps 40–49 mean the predictors moved away from the development reference before step 43. The detector then cannot single out the regime change.
- No alarm in steps 43–49 is a valid negative result. It is consistent with a change in the illicit share without a matching change in the predictors (prior shift), which predictor drift cannot detect by design.

None of these outcomes changes the detector, its limits or the models. Any revision after the replay would be a new detector that would need fresh, unseen data to evaluate.
