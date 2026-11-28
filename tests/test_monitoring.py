from dataclasses import asdict
from math import log
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from elliptic_fraud import monitoring
from elliptic_fraud.inference import FrozenSeedAverage
from elliptic_fraud.model_features import get_feature_set
from elliptic_fraud.monitoring import (
    FLOOR,
    MonitorReference,
    calibrate_reference,
    fit_histogram,
    population_stability_index,
    step_signals,
)
from elliptic_fraud.runs import read_json, write_json
from elliptic_fraud.schema import CLASSES_FILE, EDGES_FILE, FEATURES_FILE


def test_psi_matches_hand_computed_counts() -> None:
    expected = (0.75 - 0.5) * log(0.75 / 0.5) + (0.25 - 0.5) * log(0.25 / 0.5)
    assert population_stability_index([50, 50], [75, 25]) == pytest.approx(expected)
    assert population_stability_index([50, 50], [100, 100]) == 0.0


def test_quantiles_keep_tails_merge_duplicates_and_floor_empty_bins() -> None:
    histogram = fit_histogram([0, 0, 0, 0, 10])
    assert histogram.cutpoints[0] == 0
    assert len(histogram.cutpoints) < 9
    assert histogram.observed_counts([-100, 100]) == (
        1,
        *([0] * (len(histogram.cutpoints) - 1)),
        1,
    )
    constant = fit_histogram([3, 3, 3])
    assert constant.constant == 3
    assert constant.observed_counts([2, 3, 4]) == (1, 1, 1)
    assert constant.psi([3, 3]) == 0.0
    expected = 2 * (1 - FLOOR) / (1 + 2 * FLOOR) * log(1 / FLOOR)
    assert constant.psi([4, 4]) == pytest.approx(expected)


def test_dev_limits_trigger_on_shift_and_stay_quiet_without_it() -> None:
    baseline = np.tile([0.1, 0.3, 0.5, 0.7], 20)
    features = pd.DataFrame({"x": baseline, "y": baseline})
    steps = pd.Series(np.repeat(range(20, 40), 4))
    scores = pd.Series(baseline)
    reference, calibration = calibrate_reference(
        features, steps, scores, {20: 2}, pd.Series({"x": 2.0, "y": 1.0}), 0.4
    )
    assert (reference.top_limit, reference.median_limit) == (0.0, 0.0)
    assert [row["step"] for row in calibration] == list(range(20, 40))
    assert all(not row["alarm"] for row in calibration)
    assert calibration[0]["edges"] == 2 and calibration[0]["share_at_f4"] == 0.5
    assert MonitorReference.from_document(asdict(reference)) == reference

    batch = pd.DataFrame(
        {
            "x": [0.1, 0.3, 0.5, 0.7, 2.0, 2.0, 2.0, 2.0],
            "y": [0.1, 0.3, 0.5, 0.7, 2.0, 2.0, 2.0, 2.0],
        }
    )
    shifted = step_signals(
        reference,
        batch,
        pd.Series([40] * 4 + [41] * 4),
        pd.Series([0.1, 0.3, 0.5, 0.7, 0.9, 0.9, 0.9, 0.9]),
        {40: 3},
    )
    assert not shifted[0]["alarm"]
    assert (
        shifted[1]["top_alarm"] and shifted[1]["median_alarm"] and shifted[1]["alarm"]
    )
    assert shifted[1]["transactions"] == 4 and shifted[1]["edges"] == 0


def test_score_drift_alone_never_raises_the_alarm() -> None:
    baseline = np.tile([0.1, 0.3, 0.5, 0.7], 20)
    features = pd.DataFrame({"x": baseline})
    reference, _ = calibrate_reference(
        features,
        pd.Series(np.repeat(range(20, 40), 4)),
        pd.Series(baseline),
        {},
        pd.Series({"x": 1.0}),
        0.4,
    )
    (row,) = step_signals(
        reference,
        pd.DataFrame({"x": [0.1, 0.3, 0.5, 0.7]}),
        pd.Series([40] * 4),
        pd.Series([0.99] * 4),
        {},
    )
    assert row["score_psi"] > 1 and not row["alarm"]


def test_step_level_predictors_are_measured_but_never_alarm() -> None:
    baseline = np.tile([0.1, 0.3, 0.5, 0.7], 20)
    steps = pd.Series(np.repeat(range(20, 40), 4))
    # A step-level variable, like the component size, is constant per step.
    features = pd.DataFrame({"x": baseline, "size": steps.astype("float64") * 100})
    reference, _ = calibrate_reference(
        features,
        steps,
        pd.Series(baseline),
        {},
        pd.Series({"x": 1.0, "size": 5.0}),
        0.4,
    )
    assert reference.step_level == ("size",)
    assert reference.top_features == ("x",)
    (row,) = step_signals(
        reference,
        pd.DataFrame({"x": [0.1, 0.3, 0.5, 0.7], "size": [9999.0] * 4}),
        pd.Series([40] * 4),
        pd.Series([0.1, 0.3, 0.5, 0.7]),
        {},
    )
    assert row["step_level_psi"]["size"] > 1 and not row["alarm"]


def test_reference_steps_are_calibrated_without_themselves() -> None:
    values = np.tile([0.1, 0.3, 0.5, 0.7], 20)
    values[60:64] = 5.0  # step 35 differs from every other development step
    features = pd.DataFrame({"x": values})
    steps = pd.Series(np.repeat(range(20, 40), 4))
    scores = pd.Series(np.tile([0.1, 0.3, 0.5, 0.7], 20))
    reference, calibration = calibrate_reference(
        features, steps, scores, {}, pd.Series({"x": 1.0}), 0.4
    )
    held_out = next(row for row in calibration if row["step"] == 35)
    step = features.loc[steps.eq(35), "x"]
    others = features.loc[steps.between(30, 39) & ~steps.eq(35), "x"]
    assert held_out["median_feature_psi"] == pytest.approx(
        fit_histogram(others).psi(step)
    )
    assert held_out["median_feature_psi"] != pytest.approx(
        reference.predictors["x"].psi(step)
    )


def test_apply_cli_uses_only_the_graph_and_writes_aggregates(
    raw_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (raw_dir / CLASSES_FILE).unlink()
    assert (raw_dir / FEATURES_FILE).is_file() and (raw_dir / EDGES_FILE).is_file()
    contract = get_feature_set("T1b+T2+T3", "S2")
    model = FrozenSeedAverage((), (42,), "lightgbm", "synthetic-model", 0.4, contract)
    histogram = fit_histogram([0.1, 0.2, 0.3])
    reference = MonitorReference(
        histogram,
        dict.fromkeys(contract.columns, histogram),
        contract.columns[:10],
        0.4,
        0.25,
        0.25,
    )
    ref_path = tmp_path / "reference" / "frozen-reference.json"
    ref_path.parent.mkdir()
    write_json(ref_path, {})
    monkeypatch.setattr(monitoring, "_load_profile", lambda *_: ({}, reference, model))
    monkeypatch.setattr(
        monitoring,
        "mean_member_scores",
        lambda _, frame: pd.Series(0.5, index=frame.index),
    )
    output = tmp_path / "monitor"
    assert (
        monitoring.main(
            [
                "apply",
                "--reference",
                str(ref_path),
                "--model-run",
                str(tmp_path / "model"),
                "--data-dir",
                str(raw_dir),
                "--first-step",
                "1",
                "--last-step",
                "1",
                "--output-dir",
                str(output),
            ]
        )
        == 0
    )
    (artifact,) = output.glob("monitor-*/monitoring.json")
    (row,) = read_json(artifact)["steps"]
    assert row["transactions"] == 3 and row["edges"] == 2
    assert row["mean_score"] == 0.5 and row["share_at_f4"] == 1.0 and row["alarm"]
    assert len(row["top_feature_psi"]) == 10 and "tx_id" not in row


def test_archived_scores_preserve_leading_zeros_and_require_matching_steps(
    tmp_path: Path,
) -> None:
    path = tmp_path / "archive.csv"
    path.write_text(
        "tx_id,time_step,risk_score\n007,40,0.8\n005,40,0.2\n", encoding="utf-8"
    )
    observed = pd.Series([40, 40], index=pd.Index(["005", "007"], dtype="string"))
    result = monitoring._archived_scores(path, observed, (40, 40))
    assert list(result) == [0.2, 0.8]
    assert result.index.equals(observed.index)
    with pytest.raises(ValueError, match="do not align"):
        monitoring._archived_scores(path, observed + 1, (40, 40))


def test_replay_checks_committed_reference_before_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "reference" / "reference.json"
    source.parent.mkdir()
    write_json(source, {})
    monkeypatch.setattr(monitoring, "clean_git_revision", lambda: "committed")
    monkeypatch.setattr(
        monitoring.subprocess, "check_output", lambda *_, **__: "other reference"
    )
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="committed pre-registration"):
        monitoring._replay(
            source, tmp_path / "model", tmp_path / "phase5", output, "committed"
        )
    assert not output.exists()
