"""Run the configurable AdaptNC sensitivity grid for multirotor."""

import argparse

from pathlib import Path

from conformal_region_designer.online.base import validate_coverage
from conformal_region_designer.case_studies.multirotor_experiments.residual_cache import (
    load_or_generate_residuals,
    make_residual_only_inputs,
)
from conformal_region_designer.utils.adaptnc_sensitivity import (
    DEFAULT_LOCAL_COVERAGE_WINDOW,
    DEFAULT_SENSITIVITY_JOBS,
    aggregate_sensitivity_results,
    resolve_adaptnc_grid,
    resolve_sensitivity_seeds,
    run_sensitivity_grid,
    select_adaptnc_hyperparameters,
)
from conformal_region_designer.utils.comparison import (
    DEFAULT_SCORE_MEMORY_RHO,
    build_common_run_manifest,
    get_git_commit,
    save_json,
)
from run_comparison_seeds import build_calibration, generate_stream


def main():
    parser = argparse.ArgumentParser(
        description="AdaptNC window-size and score-update sensitivity: multirotor"
    )
    parser.add_argument(
        "--checkpoint-path",
        default="trained_models/lstm_residual_xy_predictor.pt",
    )
    parser.add_argument("--output-dir", default="multirotor_sensitivity_results")
    parser.add_argument(
        "--data-cache-dir",
        default="",
        help="Residual cache directory (default: OUTPUT_DIR/residual_cache).",
    )
    parser.add_argument("--T", type=int, default=6000)
    parser.add_argument(
        "--delta", type=validate_coverage, default=0.9,
        help="Target coverage probability (0 < delta < 1)",
    )
    parser.add_argument("--k-cal", type=int, default=10000)
    parser.add_argument("--k-seeds", type=int, default=1)
    parser.add_argument("--master-seed", type=int, default=0)
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Explicit seeds; when supplied, overrides --k-seeds and --master-seed.",
    )
    parser.add_argument(
        "--select-hyperparameters",
        action="store_true",
        help="Write the coverage-error grid-search ranking and selected parameters.",
    )
    parser.add_argument(
        "--window-sizes",
        type=int,
        nargs="+",
        default=None,
    )
    parser.add_argument(
        "--update-periods",
        "--t-s",
        dest="update_periods",
        type=int,
        nargs="+",
        default=None,
    )
    parser.add_argument(
        "--local-coverage-window",
        type=int,
        default=DEFAULT_LOCAL_COVERAGE_WINDOW,
        help="Fixed reporting window; it is not the swept AdaptNC window.",
    )
    parser.add_argument(
        "--score-memory-rho", type=float, default=DEFAULT_SCORE_MEMORY_RHO
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=DEFAULT_SENSITIVITY_JOBS,
        help="Maximum independent (window_size, t_s) worker processes.",
    )
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint_path)
    if not checkpoint_path.exists():
        checkpoint_path = (
            Path("notebooks/case-studies/multirotor_experiments") / checkpoint_path
        )
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint_path}")

    window_sizes, update_periods = resolve_adaptnc_grid(
        window_sizes=args.window_sizes,
        update_periods=args.update_periods,
        for_selection=args.select_hyperparameters,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data_cache_dir = (
        Path(args.data_cache_dir)
        if args.data_cache_dir
        else output_dir / "residual_cache"
    )
    seeds = resolve_sensitivity_seeds(
        seeds=args.seeds,
        k_seeds=args.k_seeds,
        master_seed=args.master_seed,
    )
    print(f"Running {len(seeds)} seed(s): {list(seeds)}")
    print(f"window_size grid: {list(window_sizes)}")
    print(f"t_s grid: {list(update_periods)}")
    print(f"parallel grid jobs: {args.jobs}")

    all_records = []
    for seed_value in seeds:
        seed = int(seed_value)
        print(f"\n{'=' * 80}\nSEED {seed}\n{'=' * 80}")

        def generate_residuals():
            stream = generate_stream(checkpoint_path, T=args.T, seed=seed)
            _, calibration_residuals = build_calibration(
                checkpoint_path, k_cal=args.k_cal, seed=seed
            )
            return stream["residuals"], calibration_residuals

        residuals, calibration_residuals, _, cache_path = load_or_generate_residuals(
            data_cache_dir,
            checkpoint_path,
            seed=seed,
            T=args.T,
            k_cal=args.k_cal,
            generate=generate_residuals,
        )
        X_stream, calibration_data = make_residual_only_inputs(
            residuals, calibration_residuals
        )
        common = {
            "delta": args.delta,
            "T": args.T,
            "k_calibration": args.k_cal,
            "seed": seed,
            "checkpoint_path": str(checkpoint_path),
            "residual_cache_path": str(cache_path),
            "git_commit": get_git_commit(),
            **build_common_run_manifest(
                case_study="multirotor_adaptnc_sensitivity",
                seed=seed,
                delta=args.delta,
                evaluation_residuals=residuals,
                calibration_residuals=calibration_residuals,
                evaluation_config={
                    "checkpoint_path": str(checkpoint_path.resolve()),
                    "prefix_len": 50,
                    "residual_only_score": True,
                },
                window_size=None,
            ),
        }
        records = run_sensitivity_grid(
            output_dir,
            common_payload=common,
            seed=seed,
            X_stream=X_stream,
            residuals=residuals,
            calibration_data=calibration_data,
            delta=args.delta,
            window_sizes=window_sizes,
            update_periods=update_periods,
            local_coverage_window=args.local_coverage_window,
            score_memory_rho=args.score_memory_rho,
            max_workers=args.jobs,
        )
        all_records.extend(records)
        seed_summary = aggregate_sensitivity_results(
            records,
            window_sizes=window_sizes,
            update_periods=update_periods,
            seeds=[seed],
            local_coverage_window=args.local_coverage_window,
        )
        save_json(output_dir / f"sensitivity_summary_seed_{seed}.json", seed_summary)

    aggregate = aggregate_sensitivity_results(
        all_records,
        window_sizes=window_sizes,
        update_periods=update_periods,
        seeds=seeds,
        local_coverage_window=args.local_coverage_window,
    )
    save_json(output_dir / "sensitivity_summary.json", aggregate)
    print(f"\nSaved aggregate summary to {output_dir / 'sensitivity_summary.json'}")
    if args.select_hyperparameters:
        selection = select_adaptnc_hyperparameters(aggregate)
        selection_path = output_dir / "hyperparameter_selection.json"
        save_json(selection_path, selection)
        selected = selection["selected"]
        print(
            "Selected "
            f"window_size={selected['window_size']}, t_s={selected['t_s']} "
            f"(coverage difference={selected['absolute_coverage_difference']:.6f})"
        )


if __name__ == "__main__":
    main()
