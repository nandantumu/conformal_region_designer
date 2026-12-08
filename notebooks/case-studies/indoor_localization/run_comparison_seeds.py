"""
Run AdaptNC variants, ACI, DtACI, SF-OGD, SAOCP, Split-CP, and Shape-CP
on the indoor localization
experiment. Saves per-timestep metrics and parameters as JSON.
AdaptNC defaults use the three-seed coverage-selection result (W=125, t_s=40).
Supports running over k randomly chosen seeds and averaging results.
"""

import argparse
import json

from pathlib import Path

import numpy as np

from conformal_region_designer.online.base import validate_coverage
from conformal_region_designer.case_studies.indoor_localization.data_generation import (
    APs,
    P0,
    PATH_LOSS_EXP,
    DT,
    generate_calibration_dataset,
    generate_calibration_dataset_dtaci,
)
from conformal_region_designer.case_studies.indoor_localization.predictor import (
    TrajectoryPredictor,
)
from conformal_region_designer.utils.adaptnc_sensitivity import (
    SELECTED_ADAPTNC_HYPERPARAMETERS,
    draw_evaluation_seeds,
)
from conformal_region_designer.utils.comparison import (
    DEFAULT_SCORE_MEMORY_RHO,
    adaptnc_result_summary,
    additional_baseline_summary,
    build_common_run_manifest,
    comparison_extensions_complete,
    ensure_additional_baseline_results,
    ensure_adaptnc_result,
    ensure_corrected_dtaci_result,
    ensure_online_baseline_results,
    online_baseline_summary,
    run_adaptnc,
    run_splitcp,
    run_shapecp,
    require_compatible_cache_directory,
    scalar_result_summary,
    get_git_commit,
    run_multi_seed,
    save_json,
)


def make_predictor():
    return TrajectoryPredictor(dt=DT, APs=APs, P0=P0, path_loss_exp=PATH_LOSS_EXP)


def build_calibration(k_cal: int, seed: int = 42):
    np.random.seed(seed)
    predictor = make_predictor()
    X_cal, Y_cal = generate_calibration_dataset(k_cal, noise=True)

    calibration_data = []
    residuals_cal = np.zeros((k_cal, 2))

    for i in range(k_cal):
        predictor.reset()
        x_feat = X_cal[i]
        y_true = Y_cal[i]
        y_pred = predictor.step(x_feat)
        residual = y_pred - y_true
        calibration_data.append((x_feat, residual))
        residuals_cal[i] = residual

    return calibration_data, residuals_cal


def build_stream(T: int, seed: int = 42):
    np.random.seed(seed)
    predictor = make_predictor()
    x_stream, y_stream = generate_calibration_dataset_dtaci(
        num_timesteps=T, noise=True, seed=seed
    )

    residuals = np.zeros((T, 2))
    predictor.reset()
    for t in range(T):
        rssi_t = x_stream[t]
        true_xy = y_stream[t]
        pred_xy = predictor.step(rssi_t)
        residuals[t] = pred_xy - true_xy

    return {"X_stream": x_stream, "residuals": residuals, "metadata": {"dt": DT}}


def _load_result(path, required_scalar_keys=()):
    """Load a result JSON and convert list fields to numpy arrays.
    Returns None if any required_scalar_keys are absent (triggers a re-run).
    """
    with open(path) as f:
        d = json.load(f)
    for k in required_scalar_keys:
        if k not in d:
            print(f"    (field '{k}' missing in cached file — will re-run)")
            return None
    for k in ("coverage", "volumes", "thresholds", "covered", "expert_weights"):
        if k in d and isinstance(d[k], list):
            d[k] = np.array(d[k])
    return d


def run_single_seed(
    output_dir,
    T,
    delta,
    k_cal,
    seed,
    score_memory_rho=DEFAULT_SCORE_MEMORY_RHO,
):
    """Run all methods for a single seed and return the summary dict."""
    selected_adaptnc = SELECTED_ADAPTNC_HYPERPARAMETERS["indoor_localization"]
    window_size = selected_adaptnc.window_size
    update_period = selected_adaptnc.update_period

    print(f"\n{'=' * 80}")
    print(f"SEED {seed}")
    print(f"{'=' * 80}")

    summary_path = output_dir / f"summary_seed_{seed}.json"
    cached_summary = None
    if summary_path.exists():
        with open(summary_path) as f:
            cached_summary = json.load(f)

    print("\nBuilding stream data...")
    stream = build_stream(T=T, seed=seed)

    print("Building calibration data...")
    calibration_data, residuals_cal = build_calibration(k_cal, seed=seed)
    print(f"Calibration data size: {len(calibration_data)}")

    common = {
        "delta": delta,
        "T": T,
        "k_calibration": k_cal,
        "seed": seed,
        "dt": DT,
        "adaptnc_window_size": window_size,
        "adaptnc_update_period": update_period,
        "adaptnc_hyperparameter_source": "three_seed_coverage_grid_search",
        "git_commit": get_git_commit(),
        **build_common_run_manifest(
            case_study="indoor_localization",
            seed=seed,
            delta=delta,
            evaluation_residuals=stream["residuals"],
            calibration_residuals=residuals_cal,
            evaluation_config={"generator": "dtaci_stream", "dt": DT},
            window_size=window_size,
        ),
    }
    require_compatible_cache_directory(
        cached_summary, output_dir, f"_seed_{seed}", common
    )
    if cached_summary is not None:
        if comparison_extensions_complete(
            cached_summary,
            output_dir,
            f"_seed_{seed}",
            T,
            delta,
            k_cal,
            window_size,
            update_period,
            common["common_run_signature"],
            score_memory_rho=score_memory_rho,
        ):
            print(f"  summary_seed_{seed}.json is complete — skipping.")
            return cached_summary

    dtaci_path = output_dir / f"dtaci_results_seed_{seed}.json"
    splitcp_path = output_dir / f"splitcp_results_seed_{seed}.json"
    shapecp_path = output_dir / f"shapecp_results_seed_{seed}.json"

    sfogd, saocp = ensure_online_baseline_results(
        output_dir,
        f"_seed_{seed}",
        common,
        stream["X_stream"],
        stream["residuals"],
        calibration_data,
        delta,
    )
    dtaci = ensure_corrected_dtaci_result(
        dtaci_path,
        common,
        stream["X_stream"],
        stream["residuals"],
        calibration_data,
        delta,
        window_size,
    )
    adaptnc_uniform, aci_experts = ensure_additional_baseline_results(
        output_dir,
        f"_seed_{seed}",
        common,
        stream["X_stream"],
        stream["residuals"],
        calibration_data,
        delta,
        window_size,
        update_period,
    )
    if cached_summary is not None:
        corrected_adaptnc = ensure_adaptnc_result(
            output_dir / f"adaptnc_results_seed_{seed}.json",
            common,
            stream["X_stream"],
            stream["residuals"],
            calibration_data,
            delta,
            window_size,
            update_period,
            replay=True,
            score_memory_rho=score_memory_rho,
        )
        corrected_adaptnc_nr = ensure_adaptnc_result(
            output_dir / f"adaptnc_noreplay_results_seed_{seed}.json",
            common,
            stream["X_stream"],
            stream["residuals"],
            calibration_data,
            delta,
            window_size,
            update_period,
            replay=False,
            score_memory_rho=score_memory_rho,
        )
        cached_summary.update(adaptnc_result_summary("adaptnc", corrected_adaptnc))
        cached_summary.update(
            adaptnc_result_summary("adaptnc_noreplay", corrected_adaptnc_nr)
        )
        cached_summary.update(online_baseline_summary("sfogd", sfogd))
        cached_summary.update(online_baseline_summary("saocp", saocp))
        cached_summary.update(scalar_result_summary("dtaci", dtaci))
        cached_summary.update(additional_baseline_summary(adaptnc_uniform, aci_experts))
        save_json(summary_path, cached_summary)
        print(
            f"  [seed {seed}] added corrected/missing baselines without rerunning valid methods."
        )
        return cached_summary

    def _run_adaptnc():
        print(f"  [seed {seed}] AdaptNC (replay) starting...")
        r = run_adaptnc(
            stream["X_stream"],
            stream["residuals"],
            calibration_data,
            delta=delta,
            replay=True,
            window_size=window_size,
            update_period=update_period,
            score_memory_rho=score_memory_rho,
            verbose=False,
            progress=False,
        )
        print(f"  [seed {seed}] AdaptNC (replay) done.")
        return r

    def _run_adaptnc_nr():
        print(f"  [seed {seed}] AdaptNC (no replay) starting...")
        r = run_adaptnc(
            stream["X_stream"],
            stream["residuals"],
            calibration_data,
            delta=delta,
            replay=False,
            window_size=window_size,
            update_period=update_period,
            score_memory_rho=score_memory_rho,
            verbose=False,
            progress=False,
        )
        print(f"  [seed {seed}] AdaptNC (no replay) done.")
        return r

    def _run_splitcp():
        r = _load_result(splitcp_path) if splitcp_path.exists() else None
        if r is not None:
            print(f"  [seed {seed}] Split-CP loaded from file.")
            return r
        print(f"  [seed {seed}] Split-CP starting...")
        r = run_splitcp(stream["residuals"], residuals_cal, delta=delta, verbose=False)
        save_json(
            splitcp_path,
            {
                **common,
                "method_params": r["params"],
                **{k: v for k, v in r.items() if k != "params"},
            },
        )
        print(f"  [seed {seed}] Split-CP done.")
        return r

    def _run_shapecp():
        r = _load_result(shapecp_path) if shapecp_path.exists() else None
        if r is not None:
            print(f"  [seed {seed}] Shape-CP loaded from file.")
            return r
        print(f"  [seed {seed}] Shape-CP starting...")
        r = run_shapecp(stream["residuals"], residuals_cal, delta=delta, verbose=False)
        save_json(
            shapecp_path,
            {
                **common,
                "method_params": r["params"],
                **{k: v for k, v in r.items() if k != "params"},
            },
        )
        print(f"  [seed {seed}] Shape-CP done.")
        return r

    print(f"\nRunning all methods for seed {seed}...")
    adaptnc = _run_adaptnc()
    adaptnc_nr = _run_adaptnc_nr()
    splitcp = _run_splitcp()
    shapecp = _run_shapecp()

    # Save per-seed JSON files
    save_json(
        output_dir / f"simulation_data_seed_{seed}.json",
        {**common, "residuals": stream["residuals"], "metadata": stream["metadata"]},
    )
    save_json(
        output_dir / f"adaptnc_results_seed_{seed}.json",
        {
            **common,
            "method_params": adaptnc["params"],
            **{k: v for k, v in adaptnc.items() if k != "params"},
        },
    )
    save_json(
        output_dir / f"adaptnc_noreplay_results_seed_{seed}.json",
        {
            **common,
            "method_params": adaptnc_nr["params"],
            **{k: v for k, v in adaptnc_nr.items() if k != "params"},
        },
    )

    summary = {
        **common,
        "adaptnc_final_coverage": float(adaptnc["coverage"][-1]),
        "adaptnc_noreplay_final_coverage": float(adaptnc_nr["coverage"][-1]),
        "dtaci_final_coverage": float(dtaci["coverage"][-1]),
        "splitcp_final_coverage": float(splitcp["coverage"][-1]),
        "shapecp_final_coverage": float(shapecp["coverage"][-1]),
        **online_baseline_summary("sfogd", sfogd),
        **online_baseline_summary("saocp", saocp),
        **scalar_result_summary("dtaci", dtaci),
        **additional_baseline_summary(adaptnc_uniform, aci_experts),
        "adaptnc_final_threshold": float(adaptnc["thresholds"][-1]),
        "adaptnc_noreplay_final_threshold": float(adaptnc_nr["thresholds"][-1]),
        "dtaci_final_threshold": float(dtaci["thresholds"][-1]),
        "splitcp_threshold": float(splitcp["threshold"]),
        "shapecp_threshold": float(shapecp["threshold"]),
        "adaptnc_mean_volume": float(
            np.nanmean(adaptnc["volumes"][~np.isinf(adaptnc["volumes"])])
        ),
        "adaptnc_noreplay_mean_volume": float(
            np.nanmean(adaptnc_nr["volumes"][~np.isinf(adaptnc_nr["volumes"])])
        ),
        "dtaci_mean_volume": float(
            np.nanmean(dtaci["volumes"][~np.isinf(dtaci["volumes"])])
        ),
        "splitcp_volume": float(splitcp["volumes"][0]),
        "shapecp_volume": float(shapecp["volumes"][0]),
        "adaptnc_runtime": float(adaptnc["runtime"]),
        "adaptnc_noreplay_runtime": float(adaptnc_nr["runtime"]),
        "dtaci_runtime": float(dtaci["runtime"]),
        "dtaci_step_mean_ms": float(dtaci["step_mean_ms"]),
        "splitcp_runtime": float(splitcp["runtime"]),
        "splitcp_step_mean_ms": float(splitcp["step_mean_ms"]),
        "shapecp_runtime": float(shapecp["runtime"]),
        "shapecp_step_mean_ms": float(shapecp["step_mean_ms"]),
        "adaptnc_observe_total_time": float(adaptnc["observe_total_time"]),
        "adaptnc_observe_mean_ms": float(adaptnc["observe_mean_ms"]),
        "adaptnc_volume_total_time": float(adaptnc["volume_total_time"]),
        "adaptnc_volume_mean_ms": float(adaptnc["volume_mean_ms"]),
        "adaptnc_coverage_eval_time": float(adaptnc["coverage_eval_time"]),
        "adaptnc_coverage_eval_mean_ms": float(adaptnc["coverage_eval_mean_ms"]),
        "adaptnc_fast_path_time": float(adaptnc["fast_path_time"]),
        "adaptnc_slow_path_time": float(adaptnc["slow_path_time"]),
        "adaptnc_fast_path_count": int(adaptnc["fast_path_count"]),
        "adaptnc_slow_path_count": int(adaptnc["slow_path_count"]),
        "adaptnc_fast_path_mean_ms": float(adaptnc["fast_path_mean_ms"]),
        "adaptnc_slow_path_mean_ms": float(adaptnc["slow_path_mean_ms"]),
        "adaptnc_slow_refit_mean_ms": float(adaptnc["slow_refit_mean_ms"]),
        "adaptnc_slow_dtaci_update_mean_ms": float(
            adaptnc["slow_dtaci_update_mean_ms"]
        ),
        "adaptnc_slow_shape_adjust_mean_ms": float(
            adaptnc["slow_shape_adjust_mean_ms"]
        ),
        "adaptnc_mean_refit_input_points": float(adaptnc["mean_refit_input_points"]),
        "adaptnc_mean_dtaci_update_points": float(adaptnc["mean_dtaci_update_points"]),
        "adaptnc_mean_replay_calibration_points": float(
            adaptnc["mean_replay_calibration_points"]
        ),
        "adaptnc_mean_dtaci_score_history_length": float(
            adaptnc["mean_dtaci_score_history_length"]
        ),
        "adaptnc_mean_region_density_points": float(
            adaptnc["mean_region_density_points"]
        ),
        "adaptnc_mean_region_cluster_count": float(
            adaptnc["mean_region_cluster_count"]
        ),
        "adaptnc_mean_region_shape_count": float(adaptnc["mean_region_shape_count"]),
        "adaptnc_region_kde_fit_time": float(adaptnc["region_kde_fit_time"]),
        "adaptnc_region_kde_resample_time": float(adaptnc["region_kde_resample_time"]),
        "adaptnc_region_kde_evaluate_time": float(adaptnc["region_kde_evaluate_time"]),
        "adaptnc_region_kde_threshold_time": float(
            adaptnc["region_kde_threshold_time"]
        ),
        "adaptnc_region_kde_filter_time": float(adaptnc["region_kde_filter_time"]),
        "adaptnc_region_shape_fit_time": float(adaptnc["region_shape_fit_time"]),
        "adaptnc_noreplay_observe_total_time": float(adaptnc_nr["observe_total_time"]),
        "adaptnc_noreplay_observe_mean_ms": float(adaptnc_nr["observe_mean_ms"]),
        "adaptnc_noreplay_volume_total_time": float(adaptnc_nr["volume_total_time"]),
        "adaptnc_noreplay_volume_mean_ms": float(adaptnc_nr["volume_mean_ms"]),
        "adaptnc_noreplay_coverage_eval_time": float(adaptnc_nr["coverage_eval_time"]),
        "adaptnc_noreplay_coverage_eval_mean_ms": float(
            adaptnc_nr["coverage_eval_mean_ms"]
        ),
        "adaptnc_noreplay_fast_path_time": float(adaptnc_nr["fast_path_time"]),
        "adaptnc_noreplay_slow_path_time": float(adaptnc_nr["slow_path_time"]),
        "adaptnc_noreplay_fast_path_count": int(adaptnc_nr["fast_path_count"]),
        "adaptnc_noreplay_slow_path_count": int(adaptnc_nr["slow_path_count"]),
        "adaptnc_noreplay_fast_path_mean_ms": float(adaptnc_nr["fast_path_mean_ms"]),
        "adaptnc_noreplay_slow_path_mean_ms": float(adaptnc_nr["slow_path_mean_ms"]),
        "adaptnc_noreplay_slow_refit_mean_ms": float(adaptnc_nr["slow_refit_mean_ms"]),
        "adaptnc_noreplay_slow_dtaci_update_mean_ms": float(
            adaptnc_nr["slow_dtaci_update_mean_ms"]
        ),
        "adaptnc_noreplay_slow_shape_adjust_mean_ms": float(
            adaptnc_nr["slow_shape_adjust_mean_ms"]
        ),
        "adaptnc_noreplay_mean_refit_input_points": float(
            adaptnc_nr["mean_refit_input_points"]
        ),
        "adaptnc_noreplay_mean_dtaci_update_points": float(
            adaptnc_nr["mean_dtaci_update_points"]
        ),
        "adaptnc_noreplay_mean_replay_calibration_points": float(
            adaptnc_nr["mean_replay_calibration_points"]
        ),
        "adaptnc_noreplay_mean_dtaci_score_history_length": float(
            adaptnc_nr["mean_dtaci_score_history_length"]
        ),
        "adaptnc_noreplay_mean_region_density_points": float(
            adaptnc_nr["mean_region_density_points"]
        ),
        "adaptnc_noreplay_mean_region_cluster_count": float(
            adaptnc_nr["mean_region_cluster_count"]
        ),
        "adaptnc_noreplay_mean_region_shape_count": float(
            adaptnc_nr["mean_region_shape_count"]
        ),
        "adaptnc_noreplay_region_kde_fit_time": float(
            adaptnc_nr["region_kde_fit_time"]
        ),
        "adaptnc_noreplay_region_kde_resample_time": float(
            adaptnc_nr["region_kde_resample_time"]
        ),
        "adaptnc_noreplay_region_kde_evaluate_time": float(
            adaptnc_nr["region_kde_evaluate_time"]
        ),
        "adaptnc_noreplay_region_kde_threshold_time": float(
            adaptnc_nr["region_kde_threshold_time"]
        ),
        "adaptnc_noreplay_region_kde_filter_time": float(
            adaptnc_nr["region_kde_filter_time"]
        ),
        "adaptnc_noreplay_region_shape_fit_time": float(
            adaptnc_nr["region_shape_fit_time"]
        ),
        "dtaci_score_eval_mean_ms": float(dtaci["score_eval_mean_ms"]),
        "dtaci_beta_compute_mean_ms": float(dtaci["beta_compute_mean_ms"]),
        "dtaci_expert_update_mean_ms": float(dtaci["expert_update_mean_ms"]),
        "dtaci_threshold_quantile_mean_ms": float(dtaci["threshold_quantile_mean_ms"]),
        "dtaci_mean_score_history_length": float(dtaci["mean_score_history_length"]),
    }

    save_json(output_dir / f"summary_seed_{seed}.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Indoor localization comparison (multi-seed)"
    )
    parser.add_argument(
        "--output-dir", type=str, default="indoor_localization_comparison_results"
    )
    parser.add_argument("--T", type=int, default=6000)
    parser.add_argument(
        "--delta", type=validate_coverage, default=0.9,
        help="Target coverage probability (0 < delta < 1)",
    )
    parser.add_argument("--k-cal", type=int, default=10000)
    parser.add_argument(
        "--score-memory-rho", type=float, default=DEFAULT_SCORE_MEMORY_RHO
    )
    parser.add_argument(
        "--k-seeds",
        type=int,
        default=1,
        help="Number of random seeds to run.",
    )
    parser.add_argument(
        "--master-seed",
        type=int,
        default=0,
        help="Master seed used to randomly draw the k seeds.",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=4,
        help="Maximum number of seeds to run concurrently.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    seeds = draw_evaluation_seeds(args.k_seeds, args.master_seed)
    print(f"Running {args.k_seeds} seed(s): {seeds}")

    run_multi_seed(
        run_single_seed,
        output_dir=output_dir,
        seeds=seeds,
        master_seed=args.master_seed,
        T=args.T,
        delta=args.delta,
        k_cal=args.k_cal,
        max_workers=args.jobs,
        score_memory_rho=args.score_memory_rho,
    )


if __name__ == "__main__":
    main()
