# Model card

This card covers the two frozen models the project serves. Every number comes from a published report, linked in each section. The models were trained on the Elliptic release, whose licence (CC BY-NC-ND 4.0) restricts redistribution of derived works, so the fitted artifacts stay local and are not published.

| | S2 triage model (primary) | S1 legacy model (deployed for real time) |
| --- | --- | --- |
| Endpoint | `POST /v2/triage`, batch | `POST /v1/score`, per transaction |
| Scoring instant | End of a completed time step | Transaction confirmation |
| Estimator | LightGBM, mean probability of five seeds (42–46) | XGBoost, 100 trees, depth 3 |
| Predictors | `T1b+T2+T3`: 4 completed-step graph features, 93 anonymous local and 72 anonymous aggregated release values (169) | `T0`: 4 incoming-ancestry counts |
| Training data | Known labels in steps 1–39 | Known labels in steps 1–29 |
| Model SHA-256 | `a7c6508b…320c` | `b66ee196…4282` |
| Availability | **Conditional on A1** | Verified at confirmation |

## Intended use

- **S2.** This model ranks the transactions of a completed step so that analysts review the most suspicious first, within a fixed capacity (50 per step by default). It supports retrospective anti-money-laundering triage. It does not make automated decisions.
- **S1.** This is a demonstration real-time score at confirmation. It is weak, and it stays deployed only because no evaluated S1 alternative passed the registered criteria.

**Out of scope.** Do not use either model to block, freeze or report a transaction without human review. Do not use S2 as a real-time score, because its inputs include the completed step. Neither model has been checked on any chain, period or data source other than the 2019 Elliptic release.

## Data and label policy

The release has 203,769 transactions, 234,355 directed funding edges and 49 time steps. 4,545 transactions are labelled illicit, 42,019 licit and 157,205 unknown. `unknown` is never a negative. It provides graph context and enters the review queue, but never the fitting or supervised metrics. Steps 1–39 are development and steps 40–49 the held-out test. [Dataset guide](../data/README.md) · [Evaluation protocol](evaluation.md)

**A1.** S2 assumes that the anonymous release values are observable by the end of their step. The public release cannot verify this. The aggregated columns include one-hop neighbours in both directions, and some local columns may summarise later activity. A development probe removed the nine columns most associated with outgoing activity. Mean step AP changed by −0.0024 ± 0.0008 (paired SE), so the S2 result does not hinge on them. That probe measures association, not availability. [Feature contracts](feature-sets.md) · [A1 sensitivity](experiments/phase3-ablation.md#a1-sensitivity)

## Selection

Feature tiers and model families were compared on four expanding walk-forward folds within steps 1–39, with a pre-declared improvement rule. S2 LightGBM was the most accurate arm within one paired SE that used the fewest columns. All hyperparameters, the 339 boosting rounds and the F4 operating threshold (0.8009) were fixed before the test. The test was accessed once for the evaluation, under a pre-registration, and every access is in the ledger. [Phase 3 ablation](experiments/phase3-ablation.md) · [Phase 4 tuning](experiments/phase4-tuning.md) · [Pre-registration](experiments/preregistration.md) · [Test ledger](experiments/test-ledger.md)

## Performance on the registered test (steps 40–49)

| Metric | S1 legacy | S2 LightGBM |
| --- | ---: | ---: |
| Mean AP per step (95% step-bootstrap CI) | 0.117 (0.062–0.172) | **0.446** (0.241–0.662) |
| Pooled AP on known labels | 0.088 | 0.751 |
| ROC-AUC on known labels | 0.626 | 0.929 |
| Known illicit found in 50 reviews per step (of 636) | 5 | 98 |
| Hits relative to random review | 0.77× | 15.0× |
| Mean transactions tied at the 50th place | 688 | 1 |
| Precision / recall at the frozen threshold | 0.092 / 0.516 | 0.967 / 0.561 |

Primary paired contrasts, with nominal 95% intervals and no multiplicity adjustment:

- **S2 LightGBM vs S2 Random Forest, same features:** +0.043 (0.008 to 0.086). The tuning and seed averaging added value.
- **S2 LightGBM vs S1 legacy:** +0.329 (0.166 to 0.501).
- **S2 LightGBM vs S1 refit on steps 1–39 (descriptive):** +0.331. The gain comes from the S2 information, not from more training data. [Final evaluation](experiments/phase5-final-evaluation.md)

## Known failure mode: step 43

A dark market closed around step 43, and the illicit share collapsed. S2 mean step AP fell from **0.881 in steps 40–42 to 0.259 in steps 43–49**, and S1 fell from 0.201 to 0.080. After step 42 the S2 queue found known illicit transactions in only two of seven steps. The original Elliptic paper reports that all of its methods failed after the same closure. [Weber et al., 2019](https://arxiv.org/abs/1908.02591) A two-step label embargo in development also cut S2 AP from 0.935 to 0.905, so performance depends on recent labels. [Step-43 split](experiments/phase5-final-evaluation.md#descriptive-split-at-step-43) · [Embargo sensitivity](experiments/phase4-tuning.md)

## Monitoring

A label-free population-stability detector was calibrated on development steps and pre-registered. It raised **no alarm in steps 40–49**. The predictors stayed within normal variation while the illicit share changed (prior shift), which predictor drift cannot detect. In operation, the label-free signals (the score distribution exposed at `/metrics` and the share above the threshold) must be paired with label feedback as it matures. [Drift report](experiments/drift-monitoring.md) · [Service metrics](serving.md#operate-and-observe)

## Explainability

Every queued S2 transaction comes with its base value and signed TreeSHAP contributions in mean member log-odds, averaged over the five seeds. The service checks that they reconstruct the mean log-odds within 2×10⁻⁶. The anonymous predictors have no published meaning, so explanations show which columns drove a rank, not why in business terms. `weak_component_size` equals the number of transactions in the step. It cannot reorder a step's queue, but it can shift scores between steps. [Batch explanations](scoring.md) · [Step-level predictor](experiments/drift-monitoring.md#implication-for-the-s2-model)

## Limitations and ethical considerations

- Labels cover 23% of transactions and are not a random sample. Queue precision over all reviewed transactions is unobserved, because about 80% of S2 queue slots are unlabelled.
- The release is a retrospective subgraph with unknown label publication dates. Results describe this sample, not live blockchain coverage.
- The test period was exposed before the final evaluation, as recorded in the ledger. The intervals describe uncertainty over ten step blocks only.
- Scores are uncalibrated, and the queue uses ranks. A false positive costs analyst time, while a false negative leaves illicit activity unreviewed. The review capacity should reflect that trade-off.
- Serving latency: about 11 ms per S1 request and 3.6 s per 5,000-transaction S2 step on a 4-core laptop CPU. [Measured performance](serving.md#measured-performance)
