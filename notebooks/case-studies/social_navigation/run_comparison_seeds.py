"""
Run AdaptNC variants, ACI, DtACI, SF-OGD, SAOCP, Split-CP, and Shape-CP
on the same
simulation data and save metrics for comparison.
Supports running over k randomly chosen seeds and averaging results.
"""

import argparse
import json

from copy import deepcopy
from pathlib import Path

import numpy as np
from tqdm.auto import trange

from conformal_region_designer.online.base import validate_coverage
from conformal_region_designer.case_studies.social_navigation.predictors import (
    load_predictor,
    load_training_data,
    predict_agent_position,
)
from conformal_region_designer.case_studies.social_navigation.sim import (
    NavigationSimulator,
    extract_features_for_agent_0,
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


def cooperation_schedule(t: int) -> float:
    """Dynamic cooperation radius schedule."""
    if t < 2000:
        return 2.0
    if t < 4000:
        return 2.0 + 3.0 * (t - 2000) / 2000
    return 5.0


def extract_region_polygons(pcr):
    """Extract polygon vertices from AdaptNC conformal region."""
    polygons = []
    if pcr is None:
        return polygons
    for shape in pcr.shapes:
        try:
            if hasattr(shape, "_generate_hsi"):
                shape._generate_hsi()
            if shape.hs is None:
                continue
            vertices = shape.hs.intersections.copy()
        except Exception:
            continue
        if vertices.size == 0:
            continue
        centroid = np.mean(vertices, axis=0)
        angles = np.arctan2(vertices[:, 1] - centroid[1], vertices[:, 0] - centroid[0])
        vertices = vertices[np.argsort(angles)]
        vertices = np.vstack([vertices, vertices[0]])
        polygons.append(vertices)
    return polygons


def generate_simulation_data(
    checkpoint_dir: Path,
    T: int = 6000,
    tau: int = 5,
    dt: float = 0.1,
    workspace_size: float = 20.0,
    seed: int = 42,
):
    """
    Generate simulation data: features, predictions, and residuals.
    """
    print("Loading model and generating simulation data...")

    state, metadata = load_predictor(save_dir=str(checkpoint_dir.resolve()))
    sequence_length = metadata.get("sequence_length", 10)
    print(f"Loaded checkpoint from: {checkpoint_dir}")
    print(f"Sequence length: {sequence_length}")

    sim = NavigationSimulator(
        n_agents=8,
        workspace_size=workspace_size,
        cooperation_radius=2.0,
        seed=seed,
    )

    n_agents = sim.get_positions().shape[0]
    radii = np.zeros(T)
    positions = np.zeros((T, n_agents, 2))
    raw_features = []
    true_positions = np.zeros((T, 2))

    print(f"Running simulation for {T} steps...")
    for t in trange(T, desc="Simulating"):
        current_radius = cooperation_schedule(t)
        for agent in sim.agents:
            agent.cooperation_radius = current_radius

        radii[t] = current_radius
        positions[t] = sim.get_positions()

        x_feat = extract_features_for_agent_0(sim)
        raw_features.append(x_feat)

        sim_copy = deepcopy(sim)
        for _ in range(tau):
            sim_copy.step(dt)
        y_true = sim_copy.agents[0].state.position
        true_positions[t] = np.asarray(y_true).reshape(-1)

        sim.step(dt)

    print("Building sequences...")
    raw_features = np.array(raw_features)
    padding = np.tile(raw_features[0], (sequence_length - 1, 1))
    padded_features = np.concatenate([padding, raw_features], axis=0)
    X_stream = np.array([padded_features[t : t + sequence_length] for t in range(T)])

    print(f"Batch predicting {T} positions...")
    pred_positions = predict_agent_position(state, X_stream)

    residuals = pred_positions - true_positions
    print(
        f"Residuals computed. Mean magnitude: {np.linalg.norm(residuals, axis=1).mean():.4f} m"
    )

    return {
        "X_stream": X_stream,
        "residuals": residuals,
        "radii": radii,
        "positions": positions,
        "state": state,
        "metadata": metadata,
    }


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
    checkpoint_dir,
    sim_tau,
    sim_dt,
    sim_workspace_size,
    score_memory_rho=DEFAULT_SCORE_MEMORY_RHO,
):
    """Run all methods for a single seed and return the summary dict."""

    print(f"\n{'=' * 80}")
    print(f"SEED {seed}")
    print(f"{'=' * 80}")

    summary_path = output_dir / f"summary_seed_{seed}.json"
    cached_summary = None
    if summary_path.exists():
        with open(summary_path) as f:
            cached_summary = json.load(f)

    # Seed numpy for calibration sampling and anything else numpy-based
    np.random.seed(seed)

    # Generate simulation data (simulator is seeded internally)
    sim_data = generate_simulation_data(
        checkpoint_dir=checkpoint_dir,
        T=T,
        tau=sim_tau,
        dt=sim_dt,
        workspace_size=sim_workspace_size,
        seed=seed,
    )

    # Prepare calibration data
    print("\nPreparing calibration data...")
    training_data = load_training_data(save_dir=str(checkpoint_dir.resolve()))
    X_train = training_data["X_train"]
    Y_train = training_data["Y_train"]

    indices = np.random.choice(len(X_train), size=k_cal, replace=False)
    X_cal = X_train[indices]
    Y_cal = Y_train[indices]

    Y_pred = predict_agent_position(sim_data["state"], X_cal)
    residuals_cal = Y_pred - Y_cal

    calibration_data = list(zip(X_cal, residuals_cal))
    print(f"Calibration data size: {len(calibration_data)}")

    selected_adaptnc = SELECTED_ADAPTNC_HYPERPARAMETERS["social_navigation"]
    window_size = selected_adaptnc.window_size
    update_period = selected_adaptnc.update_period

    dtaci_path = output_dir / f"dtaci_results_seed_{seed}.json"
    splitcp_path = output_dir / f"splitcp_results_seed_{seed}.json"
    shapecp_path = output_dir / f"shapecp_results_seed_{seed}.json"

    common_run_params = {
        "delta": delta,
        "T": T,
        "k_calibration": k_cal,
        "seed": seed,
        "checkpoint_dir": str(checkpoint_dir.resolve()),
        "sim_tau": sim_tau,
        "sim_dt": sim_dt,
        "sim_workspace_size": sim_workspace_size,
        "adaptnc_window_size": window_size,
        "adaptnc_update_period": update_period,
        "adaptnc_hyperparameter_source": "three_seed_coverage_grid_search",
        "git_commit": get_git_commit(),
    }
    common_payload = {
        "run_params": common_run_params,
        **build_common_run_manifest(
            case_study="social_navigation",
            seed=seed,
            delta=delta,
            evaluation_residuals=sim_data["residuals"],
            calibration_residuals=residuals_cal,
            evaluation_config={
                "checkpoint_dir": str(checkpoint_dir.resolve()),
                "sim_tau": sim_tau,
                "sim_dt": sim_dt,
                "sim_workspace_size": sim_workspace_size,
            },
            window_size=window_size,
        ),
    }
    require_compatible_cache_directory(
        cached_summary, output_dir, f"_seed_{seed}", common_payload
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
            common_payload["common_run_signature"],
            score_memory_rho=score_memory_rho,
        ):
            print(f"  summary_seed_{seed}.json is complete — skipping.")
            return cached_summary
    sfogd_results, saocp_results = ensure_online_baseline_results(
        output_dir,
        f"_seed_{seed}",
        common_payload,
        sim_data["X_stream"],
        sim_data["residuals"],
        calibration_data,
        delta,
    )
    dtaci_results = ensure_corrected_dtaci_result(
        dtaci_path,
        common_payload,
        sim_data["X_stream"],
        sim_data["residuals"],
        calibration_data,
        delta,
        window_size,
    )
    adaptnc_uniform_results, aci_experts = ensure_additional_baseline_results(
        output_dir,
        f"_seed_{seed}",
        common_payload,
        sim_data["X_stream"],
        sim_data["residuals"],
        calibration_data,
        delta,
        window_size,
        update_period,
    )
    if cached_summary is not None:
        corrected_adaptnc = ensure_adaptnc_result(
            output_dir / f"adaptnc_results_seed_{seed}.json",
            common_payload,
            sim_data["X_stream"],
            sim_data["residuals"],
            calibration_data,
            delta,
            window_size,
            update_period,
            replay=True,
            score_memory_rho=score_memory_rho,
        )
        corrected_adaptnc_nr = ensure_adaptnc_result(
            output_dir / f"adaptnc_noreplay_results_seed_{seed}.json",
            common_payload,
            sim_data["X_stream"],
            sim_data["residuals"],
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
        cached_summary.update(online_baseline_summary("sfogd", sfogd_results))
        cached_summary.update(online_baseline_summary("saocp", saocp_results))
        cached_summary.update(scalar_result_summary("dtaci", dtaci_results))
        cached_summary.update(
            additional_baseline_summary(adaptnc_uniform_results, aci_experts)
        )
        save_json(summary_path, cached_summary)
        print(
            f"  [seed {seed}] added corrected/missing baselines without rerunning valid methods."
        )
        return cached_summary

    def _run_adaptnc():
        print(f"  [seed {seed}] AdaptNC (replay) starting...")
        r = run_adaptnc(
            sim_data["X_stream"],
            sim_data["residuals"],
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

    def _run_adaptnc_noreplay():
        print(f"  [seed {seed}] AdaptNC (no replay) starting...")
        r = run_adaptnc(
            sim_data["X_stream"],
            sim_data["residuals"],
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
        r = (
            _load_result(splitcp_path, required_scalar_keys=("step_mean_ms",))
            if splitcp_path.exists()
            else None
        )
        if r is not None:
            print(f"  [seed {seed}] Split-CP loaded from file.")
            return r
        print(f"  [seed {seed}] Split-CP starting...")
        r = run_splitcp(
            sim_data["residuals"], residuals_cal, delta=delta, verbose=False
        )
        print(f"  [seed {seed}] Split-CP done.")
        return r

    def _run_shapecp():
        r = (
            _load_result(shapecp_path, required_scalar_keys=("step_mean_ms",))
            if shapecp_path.exists()
            else None
        )
        if r is not None:
            print(f"  [seed {seed}] Shape-CP loaded from file.")
            return r
        print(f"  [seed {seed}] Shape-CP starting...")
        r = run_shapecp(
            sim_data["residuals"], residuals_cal, delta=delta, verbose=False
        )
        print(f"  [seed {seed}] Shape-CP done.")
        return r

    print(f"\nRunning all methods for seed {seed}...")
    adaptnc_results = _run_adaptnc()
    adaptnc_noreplay_results = _run_adaptnc_noreplay()
    splitcp_results = _run_splitcp()
    shapecp_results = _run_shapecp()

    # Save per-seed JSON files
    save_json(
        output_dir / f"simulation_data_seed_{seed}.json",
        {
            "run_params": common_run_params,
            "sim_params": {
                "sequence_length": sim_data["metadata"].get("sequence_length", None),
                "n_agents": int(sim_data["positions"].shape[1]),
            },
            "residuals": sim_data["residuals"],
            "radii": sim_data["radii"],
            "positions": sim_data["positions"],
        },
    )

    save_json(
        output_dir / f"adaptnc_results_seed_{seed}.json",
        {
            **common_payload,
            "method_params": adaptnc_results["params"],
            **{key: value for key, value in adaptnc_results.items() if key != "params"},
        },
    )

    save_json(
        output_dir / f"adaptnc_noreplay_results_seed_{seed}.json",
        {
            **common_payload,
            "method_params": adaptnc_noreplay_results["params"],
            **{
                key: value
                for key, value in adaptnc_noreplay_results.items()
                if key != "params"
            },
        },
    )

    if not splitcp_path.exists():
        save_json(
            splitcp_path,
            {
                **common_payload,
                "method_params": splitcp_results["params"],
                **{k: v for k, v in splitcp_results.items() if k != "params"},
            },
        )

    if not shapecp_path.exists():
        save_json(
            shapecp_path,
            {
                **common_payload,
                "method_params": shapecp_results["params"],
                **{k: v for k, v in shapecp_results.items() if k != "params"},
            },
        )

    summary = {
        **common_run_params,
        **{
            key: common_payload[key]
            for key in ("common_run_manifest", "common_run_signature")
        },
        "adaptnc_final_coverage": float(adaptnc_results["coverage"][-1]),
        "adaptnc_noreplay_final_coverage": float(
            adaptnc_noreplay_results["coverage"][-1]
        ),
        "dtaci_final_coverage": float(dtaci_results["coverage"][-1]),
        "splitcp_final_coverage": float(splitcp_results["coverage"][-1]),
        "shapecp_final_coverage": float(shapecp_results["coverage"][-1]),
        **online_baseline_summary("sfogd", sfogd_results),
        **online_baseline_summary("saocp", saocp_results),
        **scalar_result_summary("dtaci", dtaci_results),
        **additional_baseline_summary(adaptnc_uniform_results, aci_experts),
        "adaptnc_final_threshold": float(adaptnc_results["thresholds"][-1]),
        "adaptnc_noreplay_final_threshold": float(
            adaptnc_noreplay_results["thresholds"][-1]
        ),
        "dtaci_final_threshold": float(dtaci_results["thresholds"][-1]),
        "splitcp_threshold": float(splitcp_results["threshold"]),
        "shapecp_threshold": float(shapecp_results["threshold"]),
        "adaptnc_mean_volume": float(
            np.nanmean(
                adaptnc_results["volumes"][~np.isinf(adaptnc_results["volumes"])]
            )
        ),
        "adaptnc_noreplay_mean_volume": float(
            np.nanmean(
                adaptnc_noreplay_results["volumes"][
                    ~np.isinf(adaptnc_noreplay_results["volumes"])
                ]
            )
        ),
        "dtaci_mean_volume": float(
            np.nanmean(dtaci_results["volumes"][~np.isinf(dtaci_results["volumes"])])
        ),
        "splitcp_volume": float(np.pi * splitcp_results["threshold"] ** 2),
        "shapecp_volume": float(shapecp_results["volumes"][0]),
        "adaptnc_runtime": float(adaptnc_results["runtime"]),
        "adaptnc_noreplay_runtime": float(adaptnc_noreplay_results["runtime"]),
        "dtaci_runtime": float(dtaci_results["runtime"]),
        "dtaci_step_mean_ms": float(dtaci_results["step_mean_ms"]),
        "splitcp_runtime": float(splitcp_results["runtime"]),
        "splitcp_step_mean_ms": float(splitcp_results["step_mean_ms"]),
        "shapecp_runtime": float(shapecp_results["runtime"]),
        "shapecp_step_mean_ms": float(shapecp_results["step_mean_ms"]),
        "adaptnc_observe_total_time": float(adaptnc_results["observe_total_time"]),
        "adaptnc_observe_mean_ms": float(adaptnc_results["observe_mean_ms"]),
        "adaptnc_volume_total_time": float(adaptnc_results["volume_total_time"]),
        "adaptnc_volume_mean_ms": float(adaptnc_results["volume_mean_ms"]),
        "adaptnc_coverage_eval_time": float(adaptnc_results["coverage_eval_time"]),
        "adaptnc_coverage_eval_mean_ms": float(
            adaptnc_results["coverage_eval_mean_ms"]
        ),
        "adaptnc_fast_path_time": float(adaptnc_results["fast_path_time"]),
        "adaptnc_slow_path_time": float(adaptnc_results["slow_path_time"]),
        "adaptnc_fast_path_count": int(adaptnc_results["fast_path_count"]),
        "adaptnc_slow_path_count": int(adaptnc_results["slow_path_count"]),
        "adaptnc_fast_path_mean_ms": float(adaptnc_results["fast_path_mean_ms"]),
        "adaptnc_slow_path_mean_ms": float(adaptnc_results["slow_path_mean_ms"]),
        "adaptnc_slow_refit_mean_ms": float(adaptnc_results["slow_refit_mean_ms"]),
        "adaptnc_slow_dtaci_update_mean_ms": float(
            adaptnc_results["slow_dtaci_update_mean_ms"]
        ),
        "adaptnc_slow_shape_adjust_mean_ms": float(
            adaptnc_results["slow_shape_adjust_mean_ms"]
        ),
        "adaptnc_mean_refit_input_points": float(
            adaptnc_results["mean_refit_input_points"]
        ),
        "adaptnc_mean_dtaci_update_points": float(
            adaptnc_results["mean_dtaci_update_points"]
        ),
        "adaptnc_mean_replay_calibration_points": float(
            adaptnc_results["mean_replay_calibration_points"]
        ),
        "adaptnc_mean_dtaci_score_history_length": float(
            adaptnc_results["mean_dtaci_score_history_length"]
        ),
        "adaptnc_mean_region_density_points": float(
            adaptnc_results["mean_region_density_points"]
        ),
        "adaptnc_mean_region_cluster_count": float(
            adaptnc_results["mean_region_cluster_count"]
        ),
        "adaptnc_mean_region_shape_count": float(
            adaptnc_results["mean_region_shape_count"]
        ),
        "adaptnc_region_kde_fit_time": float(adaptnc_results["region_kde_fit_time"]),
        "adaptnc_region_kde_resample_time": float(
            adaptnc_results["region_kde_resample_time"]
        ),
        "adaptnc_region_kde_evaluate_time": float(
            adaptnc_results["region_kde_evaluate_time"]
        ),
        "adaptnc_region_kde_threshold_time": float(
            adaptnc_results["region_kde_threshold_time"]
        ),
        "adaptnc_region_kde_filter_time": float(
            adaptnc_results["region_kde_filter_time"]
        ),
        "adaptnc_region_shape_fit_time": float(
            adaptnc_results["region_shape_fit_time"]
        ),
        "adaptnc_noreplay_observe_total_time": float(
            adaptnc_noreplay_results["observe_total_time"]
        ),
        "adaptnc_noreplay_observe_mean_ms": float(
            adaptnc_noreplay_results["observe_mean_ms"]
        ),
        "adaptnc_noreplay_volume_total_time": float(
            adaptnc_noreplay_results["volume_total_time"]
        ),
        "adaptnc_noreplay_volume_mean_ms": float(
            adaptnc_noreplay_results["volume_mean_ms"]
        ),
        "adaptnc_noreplay_coverage_eval_time": float(
            adaptnc_noreplay_results["coverage_eval_time"]
        ),
        "adaptnc_noreplay_coverage_eval_mean_ms": float(
            adaptnc_noreplay_results["coverage_eval_mean_ms"]
        ),
        "adaptnc_noreplay_fast_path_time": float(
            adaptnc_noreplay_results["fast_path_time"]
        ),
        "adaptnc_noreplay_slow_path_time": float(
            adaptnc_noreplay_results["slow_path_time"]
        ),
        "adaptnc_noreplay_fast_path_count": int(
            adaptnc_noreplay_results["fast_path_count"]
        ),
        "adaptnc_noreplay_slow_path_count": int(
            adaptnc_noreplay_results["slow_path_count"]
        ),
        "adaptnc_noreplay_fast_path_mean_ms": float(
            adaptnc_noreplay_results["fast_path_mean_ms"]
        ),
        "adaptnc_noreplay_slow_path_mean_ms": float(
            adaptnc_noreplay_results["slow_path_mean_ms"]
        ),
        "adaptnc_noreplay_slow_refit_mean_ms": float(
            adaptnc_noreplay_results["slow_refit_mean_ms"]
        ),
        "adaptnc_noreplay_slow_dtaci_update_mean_ms": float(
            adaptnc_noreplay_results["slow_dtaci_update_mean_ms"]
        ),
        "adaptnc_noreplay_slow_shape_adjust_mean_ms": float(
            adaptnc_noreplay_results["slow_shape_adjust_mean_ms"]
        ),
        "adaptnc_noreplay_mean_refit_input_points": float(
            adaptnc_noreplay_results["mean_refit_input_points"]
        ),
        "adaptnc_noreplay_mean_dtaci_update_points": float(
            adaptnc_noreplay_results["mean_dtaci_update_points"]
        ),
        "adaptnc_noreplay_mean_replay_calibration_points": float(
            adaptnc_noreplay_results["mean_replay_calibration_points"]
        ),
        "adaptnc_noreplay_mean_dtaci_score_history_length": float(
            adaptnc_noreplay_results["mean_dtaci_score_history_length"]
        ),
        "adaptnc_noreplay_mean_region_density_points": float(
            adaptnc_noreplay_results["mean_region_density_points"]
        ),
        "adaptnc_noreplay_mean_region_cluster_count": float(
            adaptnc_noreplay_results["mean_region_cluster_count"]
        ),
        "adaptnc_noreplay_mean_region_shape_count": float(
            adaptnc_noreplay_results["mean_region_shape_count"]
        ),
        "adaptnc_noreplay_region_kde_fit_time": float(
            adaptnc_noreplay_results["region_kde_fit_time"]
        ),
        "adaptnc_noreplay_region_kde_resample_time": float(
            adaptnc_noreplay_results["region_kde_resample_time"]
        ),
        "adaptnc_noreplay_region_kde_evaluate_time": float(
            adaptnc_noreplay_results["region_kde_evaluate_time"]
        ),
        "adaptnc_noreplay_region_kde_threshold_time": float(
            adaptnc_noreplay_results["region_kde_threshold_time"]
        ),
        "adaptnc_noreplay_region_kde_filter_time": float(
            adaptnc_noreplay_results["region_kde_filter_time"]
        ),
        "adaptnc_noreplay_region_shape_fit_time": float(
            adaptnc_noreplay_results["region_shape_fit_time"]
        ),
        "dtaci_score_eval_mean_ms": float(dtaci_results["score_eval_mean_ms"]),
        "dtaci_beta_compute_mean_ms": float(dtaci_results["beta_compute_mean_ms"]),
        "dtaci_expert_update_mean_ms": float(dtaci_results["expert_update_mean_ms"]),
        "dtaci_threshold_quantile_mean_ms": float(
            dtaci_results["threshold_quantile_mean_ms"]
        ),
        "dtaci_mean_score_history_length": float(
            dtaci_results["mean_score_history_length"]
        ),
        "adaptnc_inf_thresholds": int(np.isinf(adaptnc_results["thresholds"]).sum()),
        "adaptnc_noreplay_inf_thresholds": int(
            np.isinf(adaptnc_noreplay_results["thresholds"]).sum()
        ),
        "dtaci_inf_thresholds": int(np.isinf(dtaci_results["thresholds"]).sum()),
        "splitcp_inf_thresholds": int(np.isinf(splitcp_results["thresholds"]).sum()),
        "shapecp_inf_thresholds": int(np.isinf(shapecp_results["thresholds"]).sum()),
    }

    save_json(output_dir / f"summary_seed_{seed}.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Compare conformal methods for social navigation over multiple seeds"
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="navigation_predictor",
        help="Path to model checkpoint directory",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="comparison_results",
        help="Directory to save results",
    )
    parser.add_argument("--T", type=int, default=6000, help="Number of timesteps")
    parser.add_argument(
        "--delta", type=validate_coverage, default=0.9,
        help="Target coverage probability (0 < delta < 1)",
    )
    parser.add_argument("--k-cal", type=int, default=10000, help="Calibration set size")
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

    # Resolve checkpoint directory
    checkpoint_dir = Path(args.checkpoint_dir)
    if not checkpoint_dir.exists():
        checkpoint_dir = (
            Path("notebooks/case-studies/social_navigation") / args.checkpoint_dir
        )
        if not checkpoint_dir.exists():
            raise FileNotFoundError(
                f"Checkpoint directory not found: {args.checkpoint_dir}"
            )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    print(f"Results will be saved to: {output_dir}")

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
        checkpoint_dir=checkpoint_dir,
        sim_tau=5,
        sim_dt=0.1,
        sim_workspace_size=20.0,
        score_memory_rho=args.score_memory_rho,
    )


if __name__ == "__main__":
    main()
