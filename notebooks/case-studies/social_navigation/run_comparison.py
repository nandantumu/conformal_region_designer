"""
Run AdaptNC variants, ACI, DtACI, SF-OGD, SAOCP, Split-CP, and Shape-CP
on the same
simulation data and save metrics for comparison.
"""

import argparse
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
from conformal_region_designer.utils.comparison import (
    ACI_SUMMARY_PREFIXES,
    DEFAULT_SCORE_MEMORY_RHO,
    adaptnc_result_summary,
    additional_baseline_summary,
    build_common_run_manifest,
    comparison_extensions_complete,
    ensure_adaptnc_result,
    ensure_additional_baseline_results,
    ensure_corrected_dtaci_result,
    ensure_online_baseline_results,
    get_git_commit,
    online_baseline_summary,
    require_compatible_cache_directory,
    run_adaptnc,
    run_shapecp,
    run_splitcp,
    save_json,
    scalar_result_summary,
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

    Returns:
        dict with keys:
            - X_stream: (T, sequence_length, feature_dim) input sequences
            - residuals: (T, 2) prediction residuals
            - radii: (T,) cooperation radius at each timestep
            - positions: (T, n_agents, 2) all agent positions
            - state: loaded model state
            - metadata: model metadata
    """
    print("=" * 80)
    print("STEP 1: Loading model and generating simulation data")
    print("=" * 80)

    # Load model
    state, metadata = load_predictor(save_dir=str(checkpoint_dir.resolve()))
    sequence_length = metadata.get("sequence_length", 10)
    print(f"Loaded checkpoint from: {checkpoint_dir}")
    print(f"Sequence length: {sequence_length}")

    # Initialize simulator
    sim = NavigationSimulator(
        n_agents=8,
        workspace_size=workspace_size,
        cooperation_radius=2.0,
        seed=seed,
    )

    # Pre-allocate arrays
    n_agents = sim.get_positions().shape[0]
    radii = np.zeros(T)
    positions = np.zeros((T, n_agents, 2))
    raw_features = []
    true_positions = np.zeros((T, 2))

    # Simulate and collect features
    print(f"\nRunning simulation for {T} steps...")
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

    # Build sequences
    print("\nBuilding sequences...")
    raw_features = np.array(raw_features)
    padding = np.tile(raw_features[0], (sequence_length - 1, 1))
    padded_features = np.concatenate([padding, raw_features], axis=0)
    X_stream = np.array([padded_features[t : t + sequence_length] for t in range(T)])

    # Batch predict
    print(f"Batch predicting {T} positions...")
    pred_positions = predict_agent_position(state, X_stream)

    # Compute residuals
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


def main():
    parser = argparse.ArgumentParser(
        description="Compare conformal methods for social navigation"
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
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--score-memory-rho", type=float, default=DEFAULT_SCORE_MEMORY_RHO
    )

    args = parser.parse_args()

    np.random.seed(args.seed)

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

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    print(f"Results will be saved to: {output_dir}")

    summary_path = output_dir / "summary.json"
    cached_summary = None
    if summary_path.exists():
        import json

        with open(summary_path) as f:
            cached_summary = json.load(f)

    # Simulation hyperparameters (fixed here for transparency)
    sim_tau = 5
    sim_dt = 0.1
    sim_workspace_size = 20.0

    # Generate simulation data
    sim_data = generate_simulation_data(
        checkpoint_dir=checkpoint_dir,
        T=args.T,
        tau=sim_tau,
        dt=sim_dt,
        workspace_size=sim_workspace_size,
        seed=args.seed,
    )

    # Prepare calibration data
    print("\n" + "=" * 80)
    print("Preparing calibration data")
    print("=" * 80)

    training_data = load_training_data(save_dir=str(checkpoint_dir.resolve()))
    X_train = training_data["X_train"]
    Y_train = training_data["Y_train"]

    indices = np.random.choice(len(X_train), size=args.k_cal, replace=False)
    X_cal = X_train[indices]
    Y_cal = Y_train[indices]

    Y_pred = predict_agent_position(sim_data["state"], X_cal)
    residuals_cal = Y_pred - Y_cal

    calibration_data = list(zip(X_cal, residuals_cal))
    print(f"Calibration data size: {len(calibration_data)}")

    WINDOW_SIZE = 75
    UPDATE_PERIOD = 100

    common_run_params = {
        "delta": args.delta,
        "T": args.T,
        "k_calibration": args.k_cal,
        "seed": args.seed,
        "checkpoint_dir": str(checkpoint_dir.resolve()),
        "sim_tau": sim_tau,
        "sim_dt": sim_dt,
        "sim_workspace_size": sim_workspace_size,
        "git_commit": get_git_commit(),
    }
    common_payload = {
        "run_params": common_run_params,
        **build_common_run_manifest(
            case_study="social_navigation",
            seed=args.seed,
            delta=args.delta,
            evaluation_residuals=sim_data["residuals"],
            calibration_residuals=residuals_cal,
            evaluation_config={
                "checkpoint_dir": str(checkpoint_dir.resolve()),
                "sim_tau": sim_tau,
                "sim_dt": sim_dt,
                "sim_workspace_size": sim_workspace_size,
            },
            window_size=WINDOW_SIZE,
        ),
    }
    require_compatible_cache_directory(cached_summary, output_dir, "", common_payload)
    if cached_summary is not None:
        if comparison_extensions_complete(
            cached_summary,
            output_dir,
            "",
            args.T,
            args.delta,
            args.k_cal,
            WINDOW_SIZE,
            UPDATE_PERIOD,
            common_payload["common_run_signature"],
            score_memory_rho=args.score_memory_rho,
        ):
            print("All result files and summary fields already exist — skipping.")
            return
    sfogd_results, saocp_results = ensure_online_baseline_results(
        output_dir,
        "",
        common_payload,
        sim_data["X_stream"],
        sim_data["residuals"],
        calibration_data,
        args.delta,
        progress=True,
        verbose=True,
    )
    dtaci_results = ensure_corrected_dtaci_result(
        output_dir / "dtaci_results.json",
        common_payload,
        sim_data["X_stream"],
        sim_data["residuals"],
        calibration_data,
        args.delta,
        WINDOW_SIZE,
        progress=True,
        verbose=True,
    )
    adaptnc_uniform_results, aci_experts = ensure_additional_baseline_results(
        output_dir,
        "",
        common_payload,
        sim_data["X_stream"],
        sim_data["residuals"],
        calibration_data,
        args.delta,
        WINDOW_SIZE,
        UPDATE_PERIOD,
        progress=True,
        verbose=True,
    )
    if cached_summary is not None:
        corrected_adaptnc = ensure_adaptnc_result(
            output_dir / "adaptnc_results.json",
            common_payload,
            sim_data["X_stream"],
            sim_data["residuals"],
            calibration_data,
            args.delta,
            WINDOW_SIZE,
            UPDATE_PERIOD,
            replay=True,
            score_memory_rho=args.score_memory_rho,
            progress=True,
            verbose=True,
        )
        corrected_adaptnc_nr = ensure_adaptnc_result(
            output_dir / "adaptnc_noreplay_results.json",
            common_payload,
            sim_data["X_stream"],
            sim_data["residuals"],
            calibration_data,
            args.delta,
            WINDOW_SIZE,
            UPDATE_PERIOD,
            replay=False,
            score_memory_rho=args.score_memory_rho,
            progress=True,
            verbose=True,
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
            "Added corrected/missing online baselines without recomputing valid methods."
        )
        return

    # Run all algorithms and ablations (using shared functions from comparison module)
    print("\n" + "=" * 80)
    print("Running AdaptNC (with replay)")
    print("=" * 80)
    adaptnc_results = run_adaptnc(
        sim_data["X_stream"],
        sim_data["residuals"],
        calibration_data,
        delta=args.delta,
        replay=True,
        window_size=WINDOW_SIZE,
        update_period=UPDATE_PERIOD,
        score_memory_rho=args.score_memory_rho,
        verbose=True,
        progress=True,
    )

    print("\n" + "=" * 80)
    print("Running AdaptNC (without replay)")
    print("=" * 80)
    adaptnc_noreplay_results = run_adaptnc(
        sim_data["X_stream"],
        sim_data["residuals"],
        calibration_data,
        delta=args.delta,
        replay=False,
        window_size=WINDOW_SIZE,
        update_period=UPDATE_PERIOD,
        score_memory_rho=args.score_memory_rho,
        verbose=True,
        progress=True,
    )

    print("\n" + "=" * 80)
    print("Running Split-CP")
    print("=" * 80)
    splitcp_results = run_splitcp(
        sim_data["residuals"],
        residuals_cal,
        delta=args.delta,
        verbose=True,
    )

    print("\n" + "=" * 80)
    print("Running Shape-CP")
    print("=" * 80)
    shapecp_results = run_shapecp(
        sim_data["residuals"],
        residuals_cal,
        delta=args.delta,
        verbose=True,
    )

    # Save results as JSON
    print("\n" + "=" * 80)
    print("Saving results (JSON)")
    print("=" * 80)

    # Simulation data
    sim_payload = {
        "run_params": common_run_params,
        "sim_params": {
            "sequence_length": sim_data["metadata"].get("sequence_length", None),
            "n_agents": int(sim_data["positions"].shape[1]),
        },
        "residuals": sim_data["residuals"],
        "radii": sim_data["radii"],
        "positions": sim_data["positions"],
    }
    save_json(output_dir / "simulation_data.json", sim_payload)

    # AdaptNC results
    save_json(
        output_dir / "adaptnc_results.json",
        {
            **common_payload,
            "method_params": adaptnc_results["params"],
            **{key: value for key, value in adaptnc_results.items() if key != "params"},
        },
    )

    # AdaptNC (no replay) results
    save_json(
        output_dir / "adaptnc_noreplay_results.json",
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

    # SplitCP results
    save_json(
        output_dir / "splitcp_results.json",
        {
            **common_payload,
            "method_params": splitcp_results["params"],
            "threshold": splitcp_results["threshold"],
            "thresholds": splitcp_results["thresholds"],
            "prediction_thresholds": splitcp_results["prediction_thresholds"],
            "coverage": splitcp_results["coverage"],
            "volumes": splitcp_results["volumes"],
            "prediction_volumes": splitcp_results["prediction_volumes"],
            "covered": splitcp_results["covered"],
            "runtime": splitcp_results["runtime"],
        },
    )

    # ShapeCP results
    save_json(
        output_dir / "shapecp_results.json",
        {
            **common_payload,
            "method_params": shapecp_results["params"],
            "threshold": shapecp_results["threshold"],
            "thresholds": shapecp_results["thresholds"],
            "prediction_thresholds": shapecp_results["prediction_thresholds"],
            "coverage": shapecp_results["coverage"],
            "volumes": shapecp_results["volumes"],
            "prediction_volumes": shapecp_results["prediction_volumes"],
            "covered": shapecp_results["covered"],
            "runtime": shapecp_results["runtime"],
        },
    )

    # Save summary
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
        "splitcp_runtime": float(splitcp_results["runtime"]),
        "shapecp_runtime": float(shapecp_results["runtime"]),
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
        "adaptnc_fast_path_mean_ms": float(adaptnc_results["fast_path_mean_ms"]),
        "adaptnc_slow_path_mean_ms": float(adaptnc_results["slow_path_mean_ms"]),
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
        "adaptnc_inf_thresholds": int(np.isinf(adaptnc_results["thresholds"]).sum()),
        "adaptnc_noreplay_inf_thresholds": int(
            np.isinf(adaptnc_noreplay_results["thresholds"]).sum()
        ),
        "dtaci_inf_thresholds": int(np.isinf(dtaci_results["thresholds"]).sum()),
        "splitcp_inf_thresholds": int(np.isinf(splitcp_results["thresholds"]).sum()),
        "shapecp_inf_thresholds": int(np.isinf(shapecp_results["thresholds"]).sum()),
    }

    save_json(output_dir / "summary.json", summary)

    print("\n" + "=" * 80)
    print("COMPARISON COMPLETE")
    print("=" * 80)
    print("\nFinal Coverage:")
    print(f"  AdaptNC:  {summary['adaptnc_final_coverage']:.2%}")
    print(f"  AdaptNC (no replay): {summary['adaptnc_noreplay_final_coverage']:.2%}")
    print(
        f"  AdaptNC (Uniform Window): {summary['adaptnc_uniform_final_coverage']:.2%}"
    )
    print(f"  DtACI:    {summary['dtaci_final_coverage']:.2%}")
    print(f"  SF-OGD:   {summary['sfogd_final_coverage']:.2%}")
    print(f"  SAOCP:    {summary['saocp_final_coverage']:.2%}")
    print(f"  Split-CP: {summary['splitcp_final_coverage']:.2%}")
    print(f"  Shape-CP: {summary['shapecp_final_coverage']:.2%}")
    for gamma_key, prefix in ACI_SUMMARY_PREFIXES.items():
        print(f"  ACI (gamma={gamma_key}): {summary[f'{prefix}_final_coverage']:.2%}")
    print("\nRuntimes:")
    print(f"  AdaptNC:  {summary['adaptnc_runtime']:.2f}s")
    print(f"  AdaptNC (no replay): {summary['adaptnc_noreplay_runtime']:.2f}s")
    print(f"  AdaptNC (Uniform Window): {summary['adaptnc_uniform_runtime']:.2f}s")
    print(f"  DtACI:    {summary['dtaci_runtime']:.2f}s")
    print(f"  SF-OGD:   {summary['sfogd_runtime']:.2f}s")
    print(f"  SAOCP:    {summary['saocp_runtime']:.2f}s")
    print(f"  Split-CP: {summary['splitcp_runtime']:.2f}s")
    print(f"  Shape-CP: {summary['shapecp_runtime']:.2f}s")
    print("\nFinal Thresholds:")
    print(f"  AdaptNC:  {summary['adaptnc_final_threshold']:.4f}")
    print(f"  AdaptNC (no replay): {summary['adaptnc_noreplay_final_threshold']:.4f}")
    print(f"  DtACI:    {summary['dtaci_final_threshold']:.4f}")
    print(f"  SF-OGD:   {summary['sfogd_final_threshold']:.4f}")
    print(f"  SAOCP:    {summary['saocp_final_threshold']:.4f}")
    print(f"  Split-CP: {summary['splitcp_threshold']:.4f}")
    print(f"  Shape-CP: {summary['shapecp_threshold']:.4f}")


if __name__ == "__main__":
    main()
