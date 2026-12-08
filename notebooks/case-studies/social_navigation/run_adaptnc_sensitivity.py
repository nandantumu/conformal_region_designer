"""Run the configurable AdaptNC sensitivity grid for social navigation."""

import argparse

from pathlib import Path

import numpy as np

from conformal_region_designer.online.base import validate_coverage
from conformal_region_designer.case_studies.social_navigation.predictors import (
    load_training_data,
    predict_agent_position,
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
from run_comparison_seeds import generate_simulation_data


def main():
    parser = argparse.ArgumentParser(
        description="AdaptNC window-size and score-update sensitivity: social navigation"
    )
    parser.add_argument("--checkpoint-dir", default="navigation_predictor")
    parser.add_argument("--output-dir", default="adaptnc_sensitivity_results")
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
    parser.add_argument("--sim-tau", type=int, default=5)
    parser.add_argument("--sim-dt", type=float, default=0.1)
    parser.add_argument("--sim-workspace-size", type=float, default=20.0)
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

    checkpoint_dir = Path(args.checkpoint_dir)
    if not checkpoint_dir.exists():
        checkpoint_dir = (
            Path("notebooks/case-studies/social_navigation") / checkpoint_dir
        )
    if not checkpoint_dir.exists():
        raise FileNotFoundError(
            f"Checkpoint directory not found: {args.checkpoint_dir}"
        )

    window_sizes, update_periods = resolve_adaptnc_grid(
        window_sizes=args.window_sizes,
        update_periods=args.update_periods,
        for_selection=args.select_hyperparameters,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    seeds = resolve_sensitivity_seeds(
        seeds=args.seeds,
        k_seeds=args.k_seeds,
        master_seed=args.master_seed,
    )
    print(f"Running {len(seeds)} seed(s): {list(seeds)}")
    print(f"window_size grid: {list(window_sizes)}")
    print(f"t_s grid: {list(update_periods)}")
    print(f"parallel grid jobs: {args.jobs}")

    training_data = load_training_data(save_dir=str(checkpoint_dir.resolve()))
    X_train = training_data["X_train"]
    Y_train = training_data["Y_train"]
    all_records = []
    for seed_value in seeds:
        seed = int(seed_value)
        print(f"\n{'=' * 80}\nSEED {seed}\n{'=' * 80}")
        simulation = generate_simulation_data(
            checkpoint_dir=checkpoint_dir,
            T=args.T,
            tau=args.sim_tau,
            dt=args.sim_dt,
            workspace_size=args.sim_workspace_size,
            seed=seed,
        )
        np.random.seed(seed)
        indices = np.random.choice(len(X_train), size=args.k_cal, replace=False)
        X_cal = X_train[indices]
        Y_cal = Y_train[indices]
        calibration_residuals = (
            predict_agent_position(simulation["state"], X_cal) - Y_cal
        )
        calibration_data = list(zip(X_cal, calibration_residuals))
        common = {
            "delta": args.delta,
            "T": args.T,
            "k_calibration": args.k_cal,
            "seed": seed,
            "checkpoint_dir": str(checkpoint_dir),
            "git_commit": get_git_commit(),
            **build_common_run_manifest(
                case_study="social_navigation_adaptnc_sensitivity",
                seed=seed,
                delta=args.delta,
                evaluation_residuals=simulation["residuals"],
                calibration_residuals=calibration_residuals,
                evaluation_config={
                    "checkpoint_dir": str(checkpoint_dir.resolve()),
                    "tau": args.sim_tau,
                    "dt": args.sim_dt,
                    "workspace_size": args.sim_workspace_size,
                    "cooperation_schedule": "2m_then_linear_to_5m_then_5m",
                },
                window_size=None,
            ),
        }
        records = run_sensitivity_grid(
            output_dir,
            common_payload=common,
            seed=seed,
            X_stream=simulation["X_stream"],
            residuals=simulation["residuals"],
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
