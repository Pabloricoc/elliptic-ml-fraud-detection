# Figure provenance

Rebuild the Phase 7 figures from the repository root in the pinned development environment.

```sh
python docs/assets/build_figures.py
```

The default command uses only the published development aggregate and the [registered test report](../experiments/phase5-final-evaluation.md). Use `--output-dir` to preview the PNGs in another directory.

| Figure | Aggregate source and reading guide |
| --- | --- |
| `tier-ablation.png` | Phase 3 validation AP for the nominal tiers under both model families. Bars give the equally weighted mean across folds. Whiskers give descriptive 95% step-bootstrap intervals. |
| `development-step-ap.png` | Per-step development AP for selected Phase 3 arms. Vertical lines mark fold boundaries. |
| `test-step-ap.png` | Phase 5 per-step AP for the four frozen arms. Shading starts at step 43 and marks the registered descriptive split. |
| `queue-vs-random.png` | Phase 5 known illicit top-50 hits for each arm and the shared uniform random expectation by step. |
| `cutoff-ties.png` | Phase 5 top-50 tie mass for legacy, refit and S2 alternatives, before and after step 43. The vertical scale is logarithmic and the dashed horizontal line marks five ties. |
| `drift-by-step.png` | Label-free drift replay on steps 40–49: both alarm channels against their frozen development limits, with known illicit prevalence below for context. Rebuild it with `python docs/assets/build_drift_figure.py`, which reads only the tables in the [drift report](../experiments/drift-monitoring.md). |

The development source contains only the Phase 3 arm means and validation-step AP. Its header records the source aggregate and digest. For the ablation intervals, the script resamples five whole validation steps within each fold for each of 1,000 draws (seed 42), averages the defined AP values within each fold and weights the defined fold means equally. It uses the 2.5th and 97.5th percentiles. These are descriptive development intervals. The Phase 3 report gives fold SDs and paired SEs for its selection rule. [Phase 3 measurements](../experiments/phase3-ablation.md)

To refresh the published development inputs using already completed Phase 3 aggregate and fold reports, run the following command. This reads saved aggregate JSON reports.

```sh
python docs/assets/build_figures.py --phase3-aggregate "artifacts/experiments/phase3-<hash>.json"
```

The original portfolio figures `temporal-coverage.png`, `review-queue.png` and `shap-importance.png` describe the earlier audit and legacy replay. The script accepts the three completed legacy aggregate directories to rebuild them. `fastapi-openapi.png` shows the local S1 request contract. The banner and Python badge are original SVGs. [Legacy batch replay](../scoring.md#recorded-replay) · [Serving contract](../serving.md)
