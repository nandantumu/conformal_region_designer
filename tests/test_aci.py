import json

import numpy as np

from conformal_region_designer.online.aci_baselines import (
    ACI_GAMMAS,
    ACI_IMPLEMENTATION_VERSION,
    FixedACI,
    conformal_threshold,
    gamma_key,
    rank_statistic,
    reference_window,
    smallest_containing_miscoverage,
)
from conformal_region_designer.utils.comparison import (
    additional_baseline_summary,
    additional_baselines_complete,
    build_common_run_manifest,
    json_default,
    run_aci,
    run_aci_experts,
    run_dtaci,
    require_compatible_common_run,
    require_compatible_cache_directory,
    valid_corrected_dtaci_cache,
)


def _stream(scores):
    scores = np.asarray(scores, dtype=float)
    return np.zeros((len(scores), 1)), scores[:, None]


def _calibration(scores):
    return [(np.zeros(1), np.asarray([score], dtype=float)) for score in scores]


def _independent_higher_quantile(scores, alpha_t):
    scores = np.asarray(scores, dtype=float)
    if scores.size == 0 or alpha_t <= 0:
        return np.inf
    ordered = np.sort(scores)
    level = np.clip(1.0 - alpha_t, 0.0, 1.0)
    index = int(np.ceil(level * (len(ordered) - 1)))
    return float(ordered[index])


def test_hand_computed_one_step_aci_update():
    learner = FixedACI([1.0, 2.0, 3.0], delta=0.5, gamma=0.2, window_size=3)

    assert learner.current_threshold == 2.0
    assert learner.observe(4.0) is False
    assert learner.alpha_t == 0.4
    assert learner.score_history == [1.0, 2.0, 3.0, 4.0]


def test_hand_computed_multistep_aci_trace_and_closed_tie():
    X_stream, residuals = _stream([4.0, 4.0, 5.0])
    result = run_aci(
        X_stream,
        residuals,
        _calibration([1.0, 2.0, 3.0]),
        delta=0.5,
        gamma=0.2,
        window_size=3,
    )

    np.testing.assert_array_equal(result["prediction_thresholds"], [2.0, 4.0, 4.0])
    np.testing.assert_array_equal(result["thresholds"], [4.0, 4.0, 5.0])
    np.testing.assert_array_equal(result["covered"], [False, True, False])
    np.testing.assert_allclose(result["miscoverage_rates"], [0.5, 0.4, 0.5])
    np.testing.assert_allclose(result["post_update_miscoverage_rates"], [0.4, 0.5, 0.4])
    np.testing.assert_allclose(result["coverage"], [0.0, 0.5, 1.0 / 3.0])


def test_coverage_is_pre_update_but_threshold_and_volume_are_post_update():
    calibration = _calibration([1.0, 2.0, 3.0])
    X_a, residuals_a = _stream([0.0, 2.5])
    X_b, residuals_b = _stream([100.0, 2.5])
    result_a = run_aci(
        X_a, residuals_a, calibration, delta=0.5, gamma=0.2, window_size=3
    )
    result_b = run_aci(
        X_b, residuals_b, calibration, delta=0.5, gamma=0.2, window_size=3
    )

    assert (
        result_a["prediction_thresholds"][0]
        == result_b["prediction_thresholds"][0]
        == 2.0
    )
    assert result_a["thresholds"][0] != result_b["thresholds"][0]
    np.testing.assert_array_equal(
        result_a["covered"],
        residuals_a[:, 0] <= result_a["prediction_thresholds"],
    )
    np.testing.assert_allclose(result_a["volumes"], np.pi * result_a["thresholds"] ** 2)
    assert result_a["params"]["threshold_timing"] == "post_update"
    assert result_a["params"]["coverage_timing"] == "pre_update_prediction"


def test_reference_window_controls_threshold_and_rank_consistently():
    history = [1.0, 100.0, 2.0]
    reference = reference_window(history, window_size=2)

    np.testing.assert_array_equal(reference, [100.0, 2.0])
    assert conformal_threshold(reference, alpha_t=0.5) == 100.0
    assert rank_statistic(reference, score=50.0) == 1.0
    # The former full-history threshold was 2 and would report the opposite event.
    assert _independent_higher_quantile(history, alpha_t=0.5) == 2.0
    assert 50.0 <= conformal_threshold(reference, alpha_t=0.5)


def test_empty_and_boundary_reference_conventions():
    assert np.isinf(conformal_threshold(np.asarray([]), alpha_t=0.1))
    assert np.isinf(conformal_threshold(np.asarray([1.0, 2.0]), alpha_t=0.0))
    assert conformal_threshold(np.asarray([1.0, 2.0]), alpha_t=1.1) == 1.0
    assert rank_statistic(np.asarray([]), score=3.0) == 1.0


def test_finite_sample_beta_counterexample_and_boundary_behavior():
    reference = np.asarray([1.0, 2.0, 3.0])
    beta = smallest_containing_miscoverage(reference, 2.5)
    assert beta == 0.5

    immediately_below = beta - 1e-12
    immediately_above = beta + 1e-12
    assert 2.5 <= _independent_higher_quantile(reference, immediately_below)
    assert 2.5 > _independent_higher_quantile(reference, beta)
    assert 2.5 > _independent_higher_quantile(reference, immediately_above)


def test_finite_sample_beta_exhaustive_small_samples_and_ties():
    for reference in (
        np.asarray([1.0]),
        np.asarray([1.0, 2.0]),
        np.asarray([1.0, 1.0, 2.0]),
        np.asarray([1.0, 2.0, 3.0, 4.0]),
    ):
        for score in np.unique(
            np.concatenate((reference, reference + 0.25, [reference[-1] + 1.0]))
        ):
            beta = smallest_containing_miscoverage(reference, float(score))
            assert 0.0 <= beta <= 1.0
            if beta > 0.0:
                below = max(0.0, beta - 1e-12)
                assert score <= _independent_higher_quantile(reference, below)
            if beta < 1.0:
                above = min(1.0, beta + 1e-12)
                assert score > _independent_higher_quantile(reference, above)
            if score <= np.min(reference):
                assert score <= _independent_higher_quantile(reference, beta)
            elif beta > 0.0:
                # With method="higher", the supremum breakpoint is open.
                assert score > _independent_higher_quantile(reference, beta)


def test_singleton_dtaci_matches_fixed_aci():
    X_stream, residuals = _stream([4.0, 4.0, 5.0, 1.0, 10.0])
    calibration = _calibration([1.0, 2.0, 3.0])
    for gamma in ACI_GAMMAS:
        aci = run_aci(
            X_stream,
            residuals,
            calibration,
            delta=0.5,
            gamma=gamma,
            window_size=3,
        )
        dtaci = run_dtaci(
            X_stream,
            residuals,
            calibration,
            delta=0.5,
            gamma_candidates=[gamma],
            window_size=3,
        )
        np.testing.assert_array_equal(aci["thresholds"], dtaci["thresholds"])
        np.testing.assert_array_equal(aci["covered"], dtaci["covered"])
        np.testing.assert_array_equal(aci["volumes"], dtaci["volumes"])


def test_aci_sweep_grid_schema_independence_and_json_serialization():
    X_stream, residuals = _stream([1.0, 2.0, 3.0])
    result = run_aci_experts(
        X_stream,
        residuals,
        _calibration([1.0, 2.0, 3.0]),
        delta=0.5,
        window_size=3,
    )
    expected_keys = [gamma_key(gamma) for gamma in ACI_GAMMAS]

    assert result["gammas"] == list(ACI_GAMMAS)
    assert list(result["experts"]) == expected_keys
    first, second = (result["experts"][key] for key in expected_keys[:2])
    assert first["thresholds"] is not second["thresholds"]
    first["thresholds"][0] = -123.0
    assert second["thresholds"][0] != -123.0
    for gamma, key in zip(ACI_GAMMAS, expected_keys):
        expert = result["experts"][key]
        assert expert["params"]["gamma"] == gamma
        assert len(expert["thresholds"]) == len(residuals)
        assert len(expert["coverage"]) == len(residuals)
        assert len(expert["volumes"]) == len(residuals)
        assert len(expert["covered"]) == len(residuals)
        assert expert["runtime"] >= 0
        assert expert["step_mean_ms"] >= 0
    json.dumps(result, default=json_default)


def test_old_dtaci_cache_is_invalid_without_corrected_metadata():
    X_stream, residuals = _stream([1.0, 2.0])
    result = run_dtaci(
        X_stream,
        residuals,
        _calibration([1.0, 2.0, 3.0]),
        delta=0.5,
        window_size=3,
    )
    assert valid_corrected_dtaci_cache(result, 2, delta=0.5, window_size=3)

    old_result = dict(result)
    old_result["params"] = {
        key: value
        for key, value in result["params"].items()
        if key != "implementation_version"
    }
    assert not valid_corrected_dtaci_cache(old_result, 2, delta=0.5, window_size=3)
    assert result["params"]["implementation_version"] == ACI_IMPLEMENTATION_VERSION


def test_old_summary_is_incomplete_without_uniform_and_every_aci_gamma():
    assert not additional_baselines_complete({"dtaci_final_coverage": 0.9})

    X_stream, residuals = _stream([1.0, 2.0])
    aci = run_aci_experts(
        X_stream,
        residuals,
        _calibration([1.0, 2.0, 3.0]),
        delta=0.5,
        window_size=3,
    )
    uniform = {
        "thresholds": np.asarray([1.0, 1.0]),
        "coverage": np.asarray([1.0, 0.5]),
        "volumes": np.asarray([np.pi, np.pi]),
        "covered": np.asarray([True, False]),
        "runtime": 0.1,
        "step_mean_ms": 0.05,
    }
    summary = additional_baseline_summary(uniform, aci)
    assert additional_baselines_complete(summary)

    summary.pop("aci_gamma_1p024_runtime")
    assert not additional_baselines_complete(summary)


def test_common_run_signature_covers_configuration_and_exact_residuals():
    base = dict(
        case_study="unit",
        seed=7,
        delta=0.9,
        evaluation_residuals=np.asarray([[1.0, 2.0]]),
        calibration_residuals=np.asarray([[3.0, 4.0]]),
        evaluation_config={"slice": [10, 11]},
        window_size=5,
    )
    manifest = build_common_run_manifest(**base)
    assert (
        build_common_run_manifest(**base)["common_run_signature"]
        == manifest["common_run_signature"]
    )
    for key, changed in (
        ("seed", 8),
        ("delta", 0.8),
        ("evaluation_residuals", np.asarray([[1.0, 2.0], [3.0, 4.0]])),
        ("evaluation_residuals", np.asarray([[1.0, 2.1]])),
        ("calibration_residuals", np.asarray([[3.0, 4.0], [5.0, 6.0]])),
        ("calibration_residuals", np.asarray([[3.1, 4.0]])),
        ("window_size", 6),
    ):
        candidate = {**base, key: changed}
        assert (
            build_common_run_manifest(**candidate)["common_run_signature"]
            != manifest["common_run_signature"]
        )


def test_cache_repair_rejects_legacy_and_incompatible_common_runs():
    current = build_common_run_manifest(
        case_study="unit",
        seed=1,
        delta=0.9,
        evaluation_residuals=np.asarray([[1.0]]),
        calibration_residuals=np.asarray([[2.0]]),
        evaluation_config={"slice": [0, 1]},
        window_size=3,
    )
    require_compatible_common_run(dict(current), current)
    with np.testing.assert_raises_regex(ValueError, "no common run signature"):
        require_compatible_common_run({}, current)
    with np.testing.assert_raises_regex(ValueError, "incompatible experiment"):
        require_compatible_common_run({"common_run_signature": "different"}, current)


def test_partial_cache_directory_requires_matching_artifact_signatures(tmp_path):
    current = build_common_run_manifest(
        case_study="unit",
        seed=1,
        delta=0.9,
        evaluation_residuals=np.asarray([[1.0]]),
        calibration_residuals=np.asarray([[2.0]]),
        evaluation_config={"slice": [0, 1]},
        window_size=3,
    )
    path = tmp_path / "sfogd_results.json"
    path.write_text(json.dumps({"thresholds": [1.0]}))
    with np.testing.assert_raises_regex(ValueError, "sfogd_results.json"):
        require_compatible_cache_directory(None, tmp_path, "", current)

    path.write_text(json.dumps({**current, "thresholds": [1.0]}))
    require_compatible_cache_directory(None, tmp_path, "", current)
