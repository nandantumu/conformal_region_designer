import importlib.util
import json
from pathlib import Path

import numpy as np

from conformal_region_designer.utils import comparison


def _online_result(method, common_signature="test-signature"):
    implementation_version = (
        comparison.ACI_IMPLEMENTATION_VERSION
        if method == "ACI"
        else comparison.ONLINE_QUANTILE_IMPLEMENTATION_VERSIONS[method]
    )
    method_params = {
        "method": method,
        "delta": 0.9,
        "implementation_version": implementation_version,
        "threshold_timing": "post_update",
        "coverage_timing": "pre_update_prediction",
    }
    if method == "SAOCP":
        method_params["lifetime_base"] = 8
    result = {
        "common_run_signature": common_signature,
        "method_params": method_params,
        "thresholds": [0.5, 1.0],
        "prediction_thresholds": [0.5, 1.0],
        "coverage": [1.0, 0.5],
        "volumes": [np.pi * 0.25, np.pi],
        "covered": [True, False],
        "runtime": 0.1,
        "step_mean_ms": 0.01,
    }
    if method == "SAOCP":
        result["active_expert_counts"] = [2, 3]
        result["active_expert_start_times"] = [[1, 2], [1, 2, 3]]
    return result


def _base_result(expert_weights=True):
    result = {
        "thresholds": [0.5, 1.0],
        "coverage": [1.0, 0.5],
        "volumes": [1.0, 2.0],
        "covered": [True, False],
        "runtime": 0.2,
    }
    if expert_weights:
        result["expert_weights"] = [[0.5, 0.5], [0.4, 0.6]]
    return result


def _aci_sweep_result():
    experts = {}
    for gamma in comparison.DEFAULT_GAMMAS:
        expert = _online_result("ACI")
        expert["params"] = {"gamma": gamma}
        experts[f"{gamma:g}"] = expert
    return {
        "gammas": comparison.DEFAULT_GAMMAS,
        "experts": experts,
        "params": {"delta": 0.9},
    }


def _load_plot_module(path):
    spec = importlib.util.spec_from_file_location(f"plot_{path.parent.name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_json(path, payload):
    path.write_text(json.dumps(payload))


def test_plot_loaders_recognize_online_baselines_without_weight_matrix(tmp_path):
    root = Path(__file__).parents[1]
    plot_paths = [
        root / "notebooks/case-studies/indoor_localization/plot_comparison.py",
        root / "notebooks/case-studies/multirotor_experiments/plot_comparison.py",
        root / "notebooks/case-studies/social_navigation/plot_comparison.py",
    ]
    for index, plot_path in enumerate(plot_paths):
        result_dir = tmp_path / str(index)
        result_dir.mkdir()
        simulation = {"residuals": [[0.0, 0.0], [1.0, 0.0]]}
        if "social_navigation" in str(plot_path):
            simulation.update(
                {"radii": [2.0, 2.1], "positions": [[[0.0, 0.0]], [[0.0, 0.0]]]}
            )
        _write_json(result_dir / "simulation_data.json", simulation)
        _write_json(result_dir / "adaptnc_results.json", _base_result())
        _write_json(result_dir / "adaptnc_noreplay_results.json", _base_result())
        _write_json(result_dir / "adaptnc_uniform_results.json", _base_result())
        _write_json(result_dir / "aci_experts_results.json", _aci_sweep_result())
        _write_json(result_dir / "dtaci_results.json", _base_result())
        splitcp = _base_result(expert_weights=False)
        splitcp["threshold"] = 1.0
        _write_json(result_dir / "splitcp_results.json", splitcp)
        _write_json(result_dir / "shapecp_results.json", splitcp)
        _write_json(result_dir / "sfogd_results.json", _online_result("SF-OGD"))
        _write_json(result_dir / "saocp_results.json", _online_result("SAOCP"))
        _write_json(
            result_dir / "summary.json",
            {
                "delta": 0.9,
                "sfogd_runtime": 0.1,
                "saocp_runtime": 0.1,
            },
        )

        results = _load_plot_module(plot_path).load_results(result_dir)
        assert "sfogd" in results
        assert "saocp" in results
        assert "adaptnc_uniform" in results
        assert set(results["aci_experts"]["experts"]) == {
            f"{gamma:g}" for gamma in comparison.DEFAULT_GAMMAS
        }
        assert "expert_weights" not in results["saocp"]
        np.testing.assert_array_equal(results["saocp"]["active_expert_counts"], [2, 3])


def test_cache_helper_runs_only_missing_online_method(tmp_path, monkeypatch):
    sfogd_path = tmp_path / "sfogd_results_seed_7.json"
    _write_json(sfogd_path, _online_result("SF-OGD"))
    invalid_saocp = _online_result("SAOCP")
    invalid_saocp["method_params"]["implementation_version"] = "stale-version"
    _write_json(tmp_path / "saocp_results_seed_7.json", invalid_saocp)

    def sfogd_must_not_run(*args, **kwargs):
        raise AssertionError("valid SF-OGD cache should be reused")

    common_payload = {"seed": 7, "common_run_signature": "test-signature"}
    saocp_result = {
        **_online_result("SAOCP"),
        "params": {
            **_online_result("SAOCP")["method_params"],
        },
        "thresholds": np.array([0.5, 1.0]),
        "prediction_thresholds": np.array([0.5, 1.0]),
        "coverage": np.array([1.0, 0.5]),
        "volumes": np.array([1.0, 2.0]),
        "covered": np.array([True, False]),
        "step_times": np.array([0.01, 0.01]),
        "active_expert_counts": np.array([2, 3]),
    }

    monkeypatch.setattr(comparison, "run_sfogd", sfogd_must_not_run)
    monkeypatch.setattr(comparison, "run_saocp", lambda *args, **kwargs: saocp_result)
    sfogd, saocp = comparison.ensure_online_baseline_results(
        tmp_path,
        "_seed_7",
        common_payload,
        np.zeros((2, 1)),
        np.zeros((2, 2)),
        [],
        0.9,
    )
    assert sfogd["method_params"]["method"] == "SF-OGD"
    assert saocp["params"]["method"] == "SAOCP"
    assert (tmp_path / "saocp_results_seed_7.json").exists()


def test_uniform_window_cache_requires_replay_disabled():
    result = {
        "common_run_signature": "signature",
        "thresholds": [1.0],
        "prediction_thresholds": [0.9],
        "coverage": [1.0],
        "volumes": [np.pi],
        "prediction_volumes": [np.pi * 0.9**2],
        "covered": [True],
        "runtime": 0.1,
        "step_mean_ms": 0.1,
        "method_params": {
            "implementation_version": comparison.ADAPTNC_IMPLEMENTATION_VERSION,
            "online_protocol": "predict_observe_evaluate_update",
            "score_update_effective": "next_prediction",
            "uniform_window_weights": True,
            "replay": False,
            "delta": 0.9,
            "window_size": 5,
            "update_period": 2,
            "bw_factor": 9.0,
        },
    }
    assert comparison._valid_uniform_cache(result, 1, 0.9, 5, "signature", 2, 9.0)

    result["method_params"]["replay"] = True
    assert not comparison._valid_uniform_cache(result, 1, 0.9, 5, "signature", 2, 9.0)


def test_only_affected_adaptnc_cache_requires_new_history_metadata():
    gammas = np.asarray(comparison.DEFAULT_GAMMAS)
    result = {
        "common_run_signature": "signature",
        "thresholds": [1.0],
        "prediction_thresholds": [0.9],
        "coverage": [1.0],
        "volumes": [np.pi],
        "prediction_volumes": [np.pi * 0.9**2],
        "covered": [True],
        "runtime": 0.1,
        "step_mean_ms": 0.1,
        "slow_path_count": 1,
        "score_weight_update_times": [1],
        "score_weight_effective_sample_sizes": [1.0],
        "score_weight_maxima": [1.0],
        "score_weight_history_lengths": [1],
        "method_params": {
            "implementation_version": comparison.ADAPTNC_IMPLEMENTATION_VERSION,
            "online_protocol": "predict_observe_evaluate_update",
            "score_update_effective": "next_prediction",
            "uniform_window_weights": False,
            "replay": True,
            "delta": 0.9,
            "window_size": 5,
            "update_period": 2,
            "bw_factor": 9.0,
            "gamma_candidates": gammas.tolist(),
            "historical_weighting": ("ratio_preserving_normalized_geometric_mixture"),
            "score_memory_rho": 1.0,
            "score_memory_rates": (gammas / gammas.max()).tolist(),
            "score_memory_rate_mapping": "rho_times_gamma_over_gamma_max",
            "history_kernel_normalization": "per_expert_before_mixing",
            "history_weighting_implementation_version": (
                comparison.HISTORY_WEIGHTING_IMPLEMENTATION_VERSION
            ),
        },
    }
    assert comparison.valid_adaptnc_cache(
        result,
        1,
        0.9,
        5,
        replay=True,
        uniform_window_weights=False,
        expected_common_signature="signature",
        update_period=2,
        bw_factor=9.0,
    )

    old_adaptnc = json.loads(json.dumps(result))
    old_adaptnc["method_params"].pop("history_weighting_implementation_version")
    assert not comparison.valid_adaptnc_cache(
        old_adaptnc,
        1,
        0.9,
        5,
        replay=True,
        uniform_window_weights=False,
        expected_common_signature="signature",
        update_period=2,
        bw_factor=9.0,
    )
    assert not comparison.valid_adaptnc_cache(
        result,
        1,
        0.9,
        5,
        replay=True,
        uniform_window_weights=False,
        expected_common_signature="signature",
        update_period=2,
        bw_factor=9.0,
        score_memory_rho=0.5,
    )

    assert comparison._valid_online_baseline_cache(
        _online_result("SF-OGD", common_signature="signature"),
        2,
        "signature",
        "SF-OGD",
        0.9,
    )


def test_radial_split_uses_coverage_rank_and_closed_region():
    calibration = np.array([[1.0, 0.0], [2.0, 0.0], [9.0, 0.0]])
    stream = np.array([[2.0, 0.0], [2.01, 0.0]])
    half = comparison.run_splitcp(stream, calibration, delta=0.5)
    assert half["threshold"] == 2.0
    np.testing.assert_array_equal(half["covered"], [True, False])
    vacuous = comparison.run_splitcp(stream, calibration, delta=0.9)
    assert np.isposinf(vacuous["threshold"])
    assert vacuous["covered"].all()


def test_local_coverage_stays_aligned_for_short_streams():
    from conformal_region_designer.utils import sliding_window_coverage

    np.testing.assert_allclose(sliding_window_coverage([True, True], 5), [0.4, 0.4])
    assert sliding_window_coverage([], 5).size == 0


def test_shapecp_checks_membership_after_calibration():
    from conformal_region_designer.clustering import NoClustering
    from conformal_region_designer.density_estimation import NoOpDensityEstimator

    # A unit square is fitted first. The disjoint calibration set requires it
    # to expand by one, so the evaluation point at x=1.5 becomes covered.
    calibration = np.array(
        [[-1, -1], [-1, 1], [1, -1], [1, 1], [2, 0], [2, 0], [2, 0], [2, 0]],
        dtype=float,
    )
    stream = np.array([[1.5, 0.0], [2.5, 0.0]])
    result = comparison.run_shapecp(
        stream, calibration, delta=0.5, de=NoOpDensityEstimator(), cl=NoClustering()
    )
    np.testing.assert_allclose(result["threshold"], 1.0, atol=1e-8)
    np.testing.assert_array_equal(result["covered"], [True, False])


def test_adaptnc_cache_round_trip_preserves_summary_fields(tmp_path, monkeypatch):
    rng = np.random.default_rng(7)
    inputs = np.zeros((4, 1))
    residuals = rng.normal(size=(4, 2))
    calibration = list(zip(np.zeros((20, 1)), rng.normal(size=(20, 2))))
    kwargs = dict(
        path=tmp_path / "adaptnc_results.json",
        common_payload={"seed": 7, "delta": 0.9, "common_run_signature": "fixture"},
        X_stream=inputs,
        residuals=residuals,
        calibration_data=calibration,
        delta=0.9,
        window_size=5,
        update_period=8,
        replay=True,
    )
    fresh = comparison.ensure_adaptnc_result(**kwargs)

    def unexpected_refit(*args, **kwargs):
        raise AssertionError("Compatible saved results must be reused")

    monkeypatch.setattr(comparison, "run_adaptnc", unexpected_refit)
    cached = comparison.ensure_adaptnc_result(**kwargs)
    assert cached.keys() == fresh.keys()
    assert cached["params"] == fresh["params"]
    summary = comparison.adaptnc_result_summary("adaptnc", fresh)
    assert "adaptnc_seed" not in summary
    assert all(f"adaptnc_{key}" in summary for key in comparison.STANDARD_SUMMARY_SUFFIXES)
    assert comparison.adaptnc_result_summary("adaptnc", cached) == summary
