"""
Run AdaptNC variants, ACI, DtACI, SF-OGD, SAOCP, Split-CP, and Shape-CP
on the indoor localization
experiment. Saves per-timestep metrics and parameters as JSON.
Defaults match the notebook settings (k_cal=10k, T=6000, window_size=100, update_period=20).
"""

import argparse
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
from conformal_region_designer.utils.comparison import (
    ACI_SUMMARY_PREFIXES,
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


def main():
    parser = argparse.ArgumentParser(description="Indoor localization comparison")
    parser.add_argument(
        "--output-dir", type=str, default="indoor_localization_comparison_results"
    )
    parser.add_argument("--T", type=int, default=6000)
    parser.add_argument(
        "--delta", type=validate_coverage, default=0.9,
        help="Target coverage probability (0 < delta < 1)",
    )
    parser.add_argument("--k-cal", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--score-memory-rho", type=float, default=DEFAULT_SCORE_MEMORY_RHO
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_dir / "summary.json"
    cached_summary = None
    if summary_path.exists():
        import json

        with open(summary_path) as f:
            cached_summary = json.load(f)

    # Build data
    print("=" * 80)
    print("Building stream data")
    print("=" * 80)
    stream = build_stream(T=args.T, seed=args.seed)

    print("\n" + "=" * 80)
    print("Building calibration data")
    print("=" * 80)
    calibration_data, residuals_cal = build_calibration(args.k_cal, seed=args.seed)
    print(f"Calibration data size: {len(calibration_data)}")

    common = {
        "delta": args.delta,
        "T": args.T,
        "k_calibration": args.k_cal,
        "seed": args.seed,
        "dt": DT,
        "git_commit": get_git_commit(),
        **build_common_run_manifest(
            case_study="indoor_localization",
            seed=args.seed,
            delta=args.delta,
            evaluation_residuals=stream["residuals"],
            calibration_residuals=residuals_cal,
            evaluation_config={"generator": "dtaci_stream", "dt": DT},
            window_size=100,
        ),
    }
    require_compatible_cache_directory(cached_summary, output_dir, "", common)
    if cached_summary is not None:
        if comparison_extensions_complete(
            cached_summary,
            output_dir,
            "",
            args.T,
            args.delta,
            args.k_cal,
            100,
            20,
            common["common_run_signature"],
            score_memory_rho=args.score_memory_rho,
        ):
            print("All result files and summary fields already exist — skipping.")
            return
    sfogd, saocp = ensure_online_baseline_results(
        output_dir,
        "",
        common,
        stream["X_stream"],
        stream["residuals"],
        calibration_data,
        args.delta,
        progress=True,
        verbose=True,
    )
    dtaci = ensure_corrected_dtaci_result(
        output_dir / "dtaci_results.json",
        common,
        stream["X_stream"],
        stream["residuals"],
        calibration_data,
        args.delta,
        100,
        progress=True,
        verbose=True,
    )
    adaptnc_uniform, aci_experts = ensure_additional_baseline_results(
        output_dir,
        "",
        common,
        stream["X_stream"],
        stream["residuals"],
        calibration_data,
        args.delta,
        100,
        20,
        progress=True,
        verbose=True,
    )
    if cached_summary is not None:
        corrected_adaptnc = ensure_adaptnc_result(
            output_dir / "adaptnc_results.json",
            common,
            stream["X_stream"],
            stream["residuals"],
            calibration_data,
            args.delta,
            100,
            20,
            replay=True,
            score_memory_rho=args.score_memory_rho,
            progress=True,
            verbose=True,
        )
        corrected_adaptnc_nr = ensure_adaptnc_result(
            output_dir / "adaptnc_noreplay_results.json",
            common,
            stream["X_stream"],
            stream["residuals"],
            calibration_data,
            args.delta,
            100,
            20,
            replay=False,
            score_memory_rho=args.score_memory_rho,
            progress=True,
            verbose=True,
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
            "Added corrected/missing online baselines without recomputing valid methods."
        )
        return

    # Run methods (using shared functions from comparison module)
    print("\n" + "=" * 80)
    print("Running AdaptNC (with replay)")
    print("=" * 80)
    adaptnc = run_adaptnc(
        stream["X_stream"],
        stream["residuals"],
        calibration_data,
        delta=args.delta,
        replay=True,
        window_size=100,
        update_period=20,
        score_memory_rho=args.score_memory_rho,
        verbose=True,
        progress=True,
    )

    print("\n" + "=" * 80)
    print("Running AdaptNC (without replay)")
    print("=" * 80)
    adaptnc_nr = run_adaptnc(
        stream["X_stream"],
        stream["residuals"],
        calibration_data,
        delta=args.delta,
        replay=False,
        window_size=100,
        update_period=20,
        score_memory_rho=args.score_memory_rho,
        verbose=True,
        progress=True,
    )

    print("\n" + "=" * 80)
    print("Running Split-CP")
    print("=" * 80)
    splitcp = run_splitcp(
        stream["residuals"],
        residuals_cal,
        delta=args.delta,
        verbose=True,
    )

    print("\n" + "=" * 80)
    print("Running Shape-CP")
    print("=" * 80)
    shapecp = run_shapecp(
        stream["residuals"],
        residuals_cal,
        delta=args.delta,
        verbose=True,
    )

    # Save results
    print("\n" + "=" * 80)
    print("Saving results (JSON)")
    print("=" * 80)

    save_json(
        output_dir / "simulation_data.json",
        {**common, "residuals": stream["residuals"], "metadata": stream["metadata"]},
    )
    save_json(
        output_dir / "adaptnc_results.json",
        {
            **common,
            "method_params": adaptnc["params"],
            **{k: v for k, v in adaptnc.items() if k != "params"},
        },
    )
    save_json(
        output_dir / "adaptnc_noreplay_results.json",
        {
            **common,
            "method_params": adaptnc_nr["params"],
            **{k: v for k, v in adaptnc_nr.items() if k != "params"},
        },
    )
    save_json(
        output_dir / "splitcp_results.json",
        {
            **common,
            "method_params": splitcp["params"],
            **{k: v for k, v in splitcp.items() if k != "params"},
        },
    )
    save_json(
        output_dir / "shapecp_results.json",
        {
            **common,
            "method_params": shapecp["params"],
            **{k: v for k, v in shapecp.items() if k != "params"},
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
        "splitcp_runtime": float(splitcp["runtime"]),
        "shapecp_runtime": float(shapecp["runtime"]),
        "adaptnc_observe_total_time": float(adaptnc["observe_total_time"]),
        "adaptnc_observe_mean_ms": float(adaptnc["observe_mean_ms"]),
        "adaptnc_volume_total_time": float(adaptnc["volume_total_time"]),
        "adaptnc_volume_mean_ms": float(adaptnc["volume_mean_ms"]),
        "adaptnc_coverage_eval_time": float(adaptnc["coverage_eval_time"]),
        "adaptnc_coverage_eval_mean_ms": float(adaptnc["coverage_eval_mean_ms"]),
        "adaptnc_fast_path_time": float(adaptnc["fast_path_time"]),
        "adaptnc_slow_path_time": float(adaptnc["slow_path_time"]),
        "adaptnc_fast_path_mean_ms": float(adaptnc["fast_path_mean_ms"]),
        "adaptnc_slow_path_mean_ms": float(adaptnc["slow_path_mean_ms"]),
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
        "adaptnc_noreplay_fast_path_mean_ms": float(adaptnc_nr["fast_path_mean_ms"]),
        "adaptnc_noreplay_slow_path_mean_ms": float(adaptnc_nr["slow_path_mean_ms"]),
    }
    save_json(output_dir / "summary.json", summary)

    print("\n" + "=" * 80)
    print("COMPLETED (indoor localization)")
    print("=" * 80)
    print("\nFinal Coverage:")
    for k in [
        "adaptnc_final_coverage",
        "adaptnc_noreplay_final_coverage",
        "dtaci_final_coverage",
        "sfogd_final_coverage",
        "saocp_final_coverage",
        "splitcp_final_coverage",
        "shapecp_final_coverage",
        "adaptnc_uniform_final_coverage",
    ]:
        print(f"  {k}: {summary[k]:.3f}")
    for gamma_key, prefix in ACI_SUMMARY_PREFIXES.items():
        print(f"  ACI (gamma={gamma_key}): {summary[f'{prefix}_final_coverage']:.3f}")
    print("\nRuntimes:")
    print(f"  AdaptNC: {summary['adaptnc_runtime']:.2f}s")
    print(f"  AdaptNC (no replay): {summary['adaptnc_noreplay_runtime']:.2f}s")
    print(f"  AdaptNC (Uniform Window): {summary['adaptnc_uniform_runtime']:.2f}s")
    print(f"  DtACI: {summary['dtaci_runtime']:.2f}s")
    print(f"  SF-OGD: {summary['sfogd_runtime']:.2f}s")
    print(f"  SAOCP: {summary['saocp_runtime']:.2f}s")
    print(f"  Split-CP: {summary['splitcp_runtime']:.2f}s")
    print(f"  Shape-CP: {summary['shapecp_runtime']:.2f}s")


if __name__ == "__main__":
    main()
