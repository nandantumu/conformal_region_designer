import json

import numpy as np
import pytest

from conformal_region_designer.utils import adaptnc_sensitivity as sensitivity


def _full_result():
    return {
        "thresholds": np.array([1.0, 2.0, np.inf, 4.0]),
        "prediction_thresholds": np.array([1.0, 2.0, np.inf, 4.0]),
        "volumes": np.array([np.pi, 4 * np.pi, np.inf, 16 * np.pi]),
        "prediction_volumes": np.array([np.pi, 4 * np.pi, np.inf, 16 * np.pi]),
        "covered": np.array([True, False, True, True]),
        "runtime": 2.0,
        "step_mean_ms": 500.0,
        "score_weight_effective_sample_sizes": np.array([2.0, 4.0]),
        "params": {
            "implementation_version": sensitivity.ADAPTNC_IMPLEMENTATION_VERSION,
            "history_weighting_implementation_version": (
                sensitivity.HISTORY_WEIGHTING_IMPLEMENTATION_VERSION
            ),
        },
    }


def _common_payload():
    return {
        "common_run_signature": "signature",
        "common_run_manifest": {"case_study": "test"},
        "seed": 7,
    }


def test_default_grids_match_requested_coarse_sweep():
    assert sensitivity.DEFAULT_SENSITIVITY_WINDOW_SIZES == (
        50,
        65,
        75,
        100,
        125,
        150,
    )
    assert sensitivity.DEFAULT_SENSITIVITY_UPDATE_PERIODS == (
        20,
        25,
        50,
        100,
        150,
        200,
    )
    assert sensitivity.DEFAULT_SELECTION_WINDOW_SIZES == (
        25,
        50,
        75,
        100,
        125,
        150,
    )
    assert sensitivity.DEFAULT_SELECTION_UPDATE_PERIODS == (
        20,
        40,
        60,
        80,
        100,
        120,
        150,
    )
    assert sensitivity.DEFAULT_SELECTION_SEEDS == (0, 1, 2)


def test_selected_hyperparameters_match_completed_three_seed_searches():
    selected = sensitivity.SELECTED_ADAPTNC_HYPERPARAMETERS
    assert selected["indoor_localization"].window_size == 125
    assert selected["indoor_localization"].update_period == 40
    assert selected["multirotor_experiments"].window_size == 25
    assert selected["multirotor_experiments"].update_period == 80
    assert selected["social_navigation"].window_size == 75
    assert selected["social_navigation"].update_period == 80
    for configuration in selected.values():
        assert configuration.selection_delta == 0.9
        assert configuration.selection_seeds == (0, 1, 2)
        with pytest.raises(AttributeError):
            configuration.window_size = 1


def test_explicit_selection_seeds_override_random_seed_generation():
    assert sensitivity.resolve_sensitivity_seeds(
        seeds=[0, 1, 2], k_seeds=50, master_seed=999
    ) == (0, 1, 2)
    with pytest.raises(ValueError, match="duplicates"):
        sensitivity.resolve_sensitivity_seeds(seeds=[0, 0, 1], k_seeds=3, master_seed=0)


def test_grid_defaults_depend_on_selection_mode_and_remain_configurable():
    assert sensitivity.resolve_adaptnc_grid(
        window_sizes=None,
        update_periods=None,
        for_selection=True,
    ) == (
        sensitivity.DEFAULT_SELECTION_WINDOW_SIZES,
        sensitivity.DEFAULT_SELECTION_UPDATE_PERIODS,
    )
    assert sensitivity.resolve_adaptnc_grid(
        window_sizes=None,
        update_periods=None,
        for_selection=False,
    ) == (
        sensitivity.DEFAULT_SENSITIVITY_WINDOW_SIZES,
        sensitivity.DEFAULT_SENSITIVITY_UPDATE_PERIODS,
    )
    assert sensitivity.resolve_adaptnc_grid(
        window_sizes=[10, 20],
        update_periods=[5],
        for_selection=True,
    ) == ((10, 20), (5,))


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ([], "must not be empty"),
        ([1, 1], "must not contain duplicates"),
        ([0, 1], "positive integers"),
        ([1.5], "positive integers"),
    ],
)
def test_grid_validation_rejects_ambiguous_configs(values, message):
    with pytest.raises(ValueError, match=message):
        sensitivity.validate_sensitivity_grid(values, "grid")


def test_compact_metrics_use_prediction_timing_and_fixed_local_window():
    summary = sensitivity.summarize_sensitivity_result(
        _full_result(), delta=0.75, local_coverage_window=2
    )
    assert summary["final_coverage"] == pytest.approx(0.75)
    assert summary["absolute_coverage_error"] == pytest.approx(0.0)
    assert summary["mean_local_coverage"] == pytest.approx((0.5 + 0.5 + 1.0) / 3)
    assert summary["minimum_local_coverage"] == pytest.approx(0.5)
    assert summary["mean_finite_volume"] == pytest.approx(7 * np.pi)
    assert summary["median_finite_volume"] == pytest.approx(4 * np.pi)
    assert summary["vacuous_timesteps"] == 1
    assert summary["vacuous_fraction"] == pytest.approx(0.25)
    assert summary["mean_score_weight_effective_sample_size"] == 3.0
    assert summary["minimum_score_weight_effective_sample_size"] == 2.0


def test_grid_runner_is_cartesian_and_reuses_valid_config_caches(tmp_path, monkeypatch):
    calls = []

    def fake_run(*_args, window_size, update_period, **_kwargs):
        calls.append((window_size, update_period))
        return _full_result()

    monkeypatch.setattr(sensitivity, "run_adaptnc", fake_run)
    kwargs = {
        "output_dir": tmp_path,
        "common_payload": _common_payload(),
        "seed": 7,
        "X_stream": np.zeros((4, 1)),
        "residuals": np.zeros((4, 2)),
        "calibration_data": [(np.zeros(1), np.zeros(2))],
        "delta": 0.75,
        "window_sizes": [2, 3],
        "update_periods": [1, 4],
        "local_coverage_window": 2,
    }
    first = sensitivity.run_sensitivity_grid(**kwargs)
    second = sensitivity.run_sensitivity_grid(**kwargs)
    assert calls == [(2, 1), (2, 4), (3, 1), (3, 4)]
    assert len(first) == len(second) == 4
    assert len(list(tmp_path.glob("adaptnc_sensitivity_*.json"))) == 4
    json.dumps(first)


class _RecordingSensitivityPool:
    requested_workers = None
    terminated = False
    closed = False
    joined = False

    def __init__(self, max_workers):
        type(self).requested_workers = max_workers
        type(self).terminated = False
        type(self).closed = False
        type(self).joined = False

    def imap_unordered(self, function, jobs):
        return reversed([function(job) for job in jobs])

    def terminate(self):
        type(self).terminated = True

    def close(self):
        type(self).closed = True

    def join(self):
        type(self).joined = True


def test_grid_runner_uses_requested_workers_and_preserves_cartesian_order(
    tmp_path, monkeypatch
):
    calls = []

    def fake_run(*_args, window_size, update_period, **_kwargs):
        calls.append((window_size, update_period))
        return _full_result()

    monkeypatch.setattr(sensitivity, "run_adaptnc", fake_run)
    monkeypatch.setattr(
        sensitivity,
        "_create_sensitivity_worker_pool",
        lambda max_workers: _RecordingSensitivityPool(max_workers),
    )
    records = sensitivity.run_sensitivity_grid(
        tmp_path,
        common_payload=_common_payload(),
        seed=7,
        X_stream=np.zeros((4, 1)),
        residuals=np.zeros((4, 2)),
        calibration_data=[(np.zeros(1), np.zeros(2))],
        delta=0.75,
        window_sizes=[2, 3],
        update_periods=[1, 4],
        local_coverage_window=2,
        max_workers=3,
    )

    assert _RecordingSensitivityPool.requested_workers == 3
    assert not _RecordingSensitivityPool.terminated
    assert _RecordingSensitivityPool.closed
    assert _RecordingSensitivityPool.joined
    assert calls == [(2, 1), (2, 4), (3, 1), (3, 4)]
    assert [
        (
            record["sensitivity_params"]["window_size"],
            record["sensitivity_params"]["update_period"],
        )
        for record in records
    ] == [(2, 1), (2, 4), (3, 1), (3, 4)]


def test_grid_runner_executes_cached_jobs_in_real_worker_processes(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        sensitivity, "run_adaptnc", lambda *_args, **_kwargs: _full_result()
    )
    common_kwargs = {
        "output_dir": tmp_path,
        "common_payload": _common_payload(),
        "seed": 7,
        "X_stream": np.zeros((4, 1)),
        "residuals": np.zeros((4, 2)),
        "calibration_data": [(np.zeros(1), np.zeros(2))],
        "delta": 0.75,
        "local_coverage_window": 2,
    }
    for window_size in (2, 3):
        sensitivity.ensure_sensitivity_result(
            **common_kwargs,
            window_size=window_size,
            update_period=1,
        )

    records = sensitivity.run_sensitivity_grid(
        **common_kwargs,
        window_sizes=[2, 3],
        update_periods=[1],
        max_workers=2,
    )

    assert [record["sensitivity_params"]["window_size"] for record in records] == [
        2,
        3,
    ]


class _InterruptingSensitivityPool(_RecordingSensitivityPool):
    def imap_unordered(self, function, jobs):
        del function, jobs
        raise KeyboardInterrupt


def test_parallel_grid_runner_terminates_workers_on_ctrl_c(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sensitivity,
        "_create_sensitivity_worker_pool",
        lambda max_workers: _InterruptingSensitivityPool(max_workers),
    )
    with pytest.raises(SystemExit) as exit_info:
        sensitivity.run_sensitivity_grid(
            tmp_path,
            common_payload=_common_payload(),
            seed=7,
            X_stream=np.zeros((4, 1)),
            residuals=np.zeros((4, 2)),
            calibration_data=[(np.zeros(1), np.zeros(2))],
            delta=0.75,
            window_sizes=[2, 3],
            update_periods=[1],
            local_coverage_window=2,
            max_workers=2,
        )

    assert exit_info.value.code == 130
    assert _InterruptingSensitivityPool.terminated
    assert not _InterruptingSensitivityPool.closed
    assert _InterruptingSensitivityPool.joined


@pytest.mark.parametrize("max_workers", [0, -1, 1.5, True])
def test_grid_runner_rejects_invalid_worker_counts(tmp_path, max_workers):
    with pytest.raises(ValueError, match="positive integer"):
        sensitivity.run_sensitivity_grid(
            tmp_path,
            common_payload=_common_payload(),
            seed=7,
            X_stream=np.zeros((4, 1)),
            residuals=np.zeros((4, 2)),
            calibration_data=[(np.zeros(1), np.zeros(2))],
            delta=0.75,
            window_sizes=[2],
            update_periods=[1],
            local_coverage_window=2,
            max_workers=max_workers,
        )


def test_changed_grid_parameter_invalidates_only_that_configuration(
    tmp_path, monkeypatch
):
    calls = 0

    def fake_run(*_args, **_kwargs):
        nonlocal calls
        calls += 1
        return _full_result()

    monkeypatch.setattr(sensitivity, "run_adaptnc", fake_run)
    common = _common_payload()
    base_kwargs = {
        "output_dir": tmp_path,
        "common_payload": common,
        "seed": 7,
        "X_stream": np.zeros((4, 1)),
        "residuals": np.zeros((4, 2)),
        "calibration_data": [(np.zeros(1), np.zeros(2))],
        "delta": 0.75,
        "window_size": 2,
        "update_period": 1,
        "local_coverage_window": 2,
    }
    sensitivity.ensure_sensitivity_result(**base_kwargs)
    sensitivity.ensure_sensitivity_result(**base_kwargs)
    assert calls == 1

    sensitivity.ensure_sensitivity_result(**{**base_kwargs, "score_memory_rho": 0.5})
    assert calls == 2


@pytest.mark.parametrize(
    "version_key",
    ["implementation_version", "history_weighting_implementation_version"],
)
def test_algorithm_changes_invalidate_tuning_cache(tmp_path, monkeypatch, version_key):
    calls = []

    def fake_run(*_args, **_kwargs):
        calls.append(True)
        return _full_result()

    monkeypatch.setattr(sensitivity, "run_adaptnc", fake_run)
    kwargs = {
        "output_dir": tmp_path,
        "common_payload": _common_payload(),
        "seed": 7,
        "X_stream": np.zeros((4, 1)),
        "residuals": np.zeros((4, 2)),
        "calibration_data": [(np.zeros(1), np.zeros(2))],
        "delta": 0.75,
        "window_size": 2,
        "update_period": 1,
    }
    sensitivity.ensure_sensitivity_result(**kwargs)
    path = tmp_path / sensitivity.sensitivity_result_filename(2, 1, 7)
    cached = json.loads(path.read_text())
    cached["method_params"][version_key] = "older_algorithm"
    path.write_text(json.dumps(cached))

    refreshed = sensitivity.ensure_sensitivity_result(**kwargs)
    sensitivity.ensure_sensitivity_result(**kwargs)

    assert len(calls) == 2
    assert (
        refreshed["method_params"][version_key] == _full_result()["params"][version_key]
    )


def test_aggregation_reports_mean_and_std_for_each_grid_point():
    records = []
    for seed, runtime in [(1, 2.0), (2, 4.0)]:
        result = _full_result()
        result["runtime"] = runtime
        record = {
            "seed": seed,
            "common_run_manifest": {"case_study": "test"},
            "sensitivity_params": {
                "delta": 0.75,
                "window_size": 2,
                "update_period": 3,
                "score_memory_rho": 1.0,
            },
            "metrics": sensitivity.summarize_sensitivity_result(
                result, delta=0.75, local_coverage_window=2
            ),
        }
        records.append(record)
    aggregate = sensitivity.aggregate_sensitivity_results(
        records,
        window_sizes=[2],
        update_periods=[3],
        seeds=[1, 2],
        local_coverage_window=2,
    )
    entry = aggregate["grid"]["window_2__ts_3"]
    assert entry["num_seeds"] == 2
    assert entry["runtime_mean"] == 3.0
    assert entry["runtime_std"] == 1.0
    assert aggregate["case_study"] == "test"
    assert aggregate["target_coverage"] == 0.75


def _selection_entry(window_size, update_period, coverage, seed_error):
    return {
        "window_size": window_size,
        "update_period": update_period,
        "num_seeds": 3,
        "final_coverage_mean": coverage,
        "final_coverage_std": 0.02,
        "absolute_coverage_error_mean": seed_error,
        "mean_finite_volume_mean": 4.0,
        "vacuous_fraction_mean": 0.0,
        "runtime_mean": 2.0,
    }


def test_selection_minimizes_target_error_of_mean_actual_coverage():
    summary = {
        "case_study": "test",
        "delta": 0.9,
        "target_coverage": 0.9,
        "seeds": [0, 1, 2],
        "window_sizes": [50, 65],
        "update_periods": [20],
        "grid": {
            # Seedwise under/overcoverage can cancel to exact aggregate coverage.
            "window_50__ts_20": _selection_entry(50, 20, 0.9, 0.1),
            "window_65__ts_20": _selection_entry(65, 20, 0.89, 0.01),
        },
    }
    selection = sensitivity.select_adaptnc_hyperparameters(summary)
    assert selection["selection_seeds"] == [0, 1, 2]
    assert selection["selected"]["window_size"] == 50
    assert selection["selected"]["t_s"] == 20
    assert selection["selected"]["absolute_coverage_difference"] == pytest.approx(0.0)
    assert selection["selected"]["mean_seed_absolute_coverage_difference"] == 0.1
    json.dumps(selection)


def test_selection_ties_use_volume_then_deterministic_configuration_order():
    summary = {
        "case_study": "test",
        "delta": 0.9,
        "target_coverage": 0.9,
        "seeds": [0, 1, 2],
        "window_sizes": [100, 50],
        "update_periods": [100, 20],
        "grid": {
            "window_100__ts_20": {
                **_selection_entry(100, 20, 0.91, 0.01),
                "mean_finite_volume_mean": 1.0,
            },
            "window_50__ts_100": {
                **_selection_entry(50, 100, 0.89, 0.01),
                "mean_finite_volume_mean": 1000.0,
                "runtime_mean": 1000.0,
            },
            "window_50__ts_20": _selection_entry(50, 20, 0.91, 0.01),
        },
    }
    selection = sensitivity.select_adaptnc_hyperparameters(summary)
    assert selection["selected"]["window_size"] == 100
    assert selection["selected"]["t_s"] == 20
    assert selection["tie_breaking"] == (
        "lower_mean_finite_volume_then_smaller_window_size_then_smaller_t_s"
    )

    # Equal volumes retain a stable configuration ordering.
    summary["grid"]["window_100__ts_20"]["mean_finite_volume_mean"] = 4.0
    assert (
        sensitivity.select_adaptnc_hyperparameters(summary)["selected"]["window_size"]
        == 50
    )

    # An undefined finite-volume mean cannot win a coverage tie.
    summary["grid"]["window_50__ts_20"]["mean_finite_volume_mean"] = np.nan
    assert (
        sensitivity.select_adaptnc_hyperparameters(summary)["selected"]["window_size"]
        == 100
    )
