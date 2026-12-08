"""Utilities for cacheable AdaptNC sensitivity and hyperparameter grid search."""

from __future__ import annotations

import json
import multiprocessing
import signal

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from conformal_region_designer.utils.comparison import (
    ADAPTNC_IMPLEMENTATION_VERSION,
    DEFAULT_SCORE_MEMORY_RHO,
    HISTORY_WEIGHTING_IMPLEMENTATION_VERSION,
    run_adaptnc,
    save_json,
)


ADAPTNC_SENSITIVITY_IMPLEMENTATION_VERSION = "adaptnc_sensitivity_grid_coverage_v2"
ADAPTNC_SELECTION_IMPLEMENTATION_VERSION = "coverage_error_volume_grid_selection_v3"
DEFAULT_SENSITIVITY_WINDOW_SIZES = (50, 65, 75, 100, 125, 150)
DEFAULT_SENSITIVITY_UPDATE_PERIODS = (20, 25, 50, 100, 150, 200)
DEFAULT_SELECTION_WINDOW_SIZES = (25, 50, 75, 100, 125, 150)
DEFAULT_SELECTION_UPDATE_PERIODS = (20, 40, 60, 80, 100, 120, 150)
DEFAULT_LOCAL_COVERAGE_WINDOW = 100
DEFAULT_SELECTION_SEEDS = (0, 1, 2)
DEFAULT_SENSITIVITY_JOBS = 4


@dataclass(frozen=True)
class SelectedAdaptNCHyperparameters:
    """One case study's three-seed AdaptNC coverage-selection result."""

    window_size: int
    update_period: int
    selection_delta: float = 0.9
    selection_seeds: tuple[int, ...] = DEFAULT_SELECTION_SEEDS
    selection_objective: str = (
        "absolute_difference_between_target_and_mean_actual_coverage"
    )


SELECTED_ADAPTNC_HYPERPARAMETERS = {
    "indoor_localization": SelectedAdaptNCHyperparameters(125, 40),
    "multirotor_experiments": SelectedAdaptNCHyperparameters(25, 80),
    "social_navigation": SelectedAdaptNCHyperparameters(75, 80),
}

SENSITIVITY_METRICS = (
    "final_coverage",
    "absolute_coverage_error",
    "mean_local_coverage",
    "minimum_local_coverage",
    "mean_finite_volume",
    "median_finite_volume",
    "vacuous_timesteps",
    "vacuous_fraction",
    "runtime",
    "step_mean_ms",
    "mean_score_weight_effective_sample_size",
    "minimum_score_weight_effective_sample_size",
)


def validate_sensitivity_grid(values: Sequence[int], name: str) -> tuple[int, ...]:
    """Validate and retain the user-specified order of a positive integer grid."""
    validated = []
    for value in values:
        if isinstance(value, bool) or int(value) != value or int(value) <= 0:
            raise ValueError(f"{name} must contain only positive integers")
        validated.append(int(value))
    if not validated:
        raise ValueError(f"{name} must not be empty")
    if len(set(validated)) != len(validated):
        raise ValueError(f"{name} must not contain duplicates")
    return tuple(validated)


def validate_sensitivity_jobs(max_workers: int) -> int:
    """Validate the number of independent grid configurations run at once."""
    if isinstance(max_workers, bool) or int(max_workers) != max_workers:
        raise ValueError("max_workers must be a positive integer")
    max_workers = int(max_workers)
    if max_workers < 1:
        raise ValueError("max_workers must be a positive integer")
    return max_workers


def resolve_adaptnc_grid(
    *,
    window_sizes: Sequence[int] | None,
    update_periods: Sequence[int] | None,
    for_selection: bool,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Resolve configurable grids without conflating selection and sensitivity."""
    default_window_sizes = (
        DEFAULT_SELECTION_WINDOW_SIZES
        if for_selection
        else DEFAULT_SENSITIVITY_WINDOW_SIZES
    )
    default_update_periods = (
        DEFAULT_SELECTION_UPDATE_PERIODS
        if for_selection
        else DEFAULT_SENSITIVITY_UPDATE_PERIODS
    )
    return (
        validate_sensitivity_grid(
            default_window_sizes if window_sizes is None else window_sizes,
            "window_sizes",
        ),
        validate_sensitivity_grid(
            default_update_periods if update_periods is None else update_periods,
            "update_periods",
        ),
    )


def draw_evaluation_seeds(k_seeds: int, master_seed: int) -> list[int]:
    """Keep the paper RNG sequence and replace duplicate or pilot evaluation seeds."""
    limit = 100_000
    maximum = limit - len(DEFAULT_SELECTION_SEEDS)
    if not 1 <= k_seeds <= maximum:
        raise ValueError(f"k_seeds must be between 1 and {maximum}")
    rng = np.random.default_rng(master_seed)
    seeds = rng.integers(0, limit, size=k_seeds).tolist()
    seen = set(DEFAULT_SELECTION_SEEDS)
    replace = []
    for index, seed in enumerate(seeds):
        if seed in seen:
            replace.append(index)
        seen.add(seed)
    if replace:
        available = np.array(sorted(set(range(limit)) - seen))
        draws = rng.choice(available, size=len(replace), replace=False)
        for index, seed in zip(replace, draws):
            seeds[index] = int(seed)
    return seeds


def resolve_sensitivity_seeds(
    *,
    seeds: Sequence[int] | None,
    k_seeds: int,
    master_seed: int,
) -> tuple[int, ...]:
    """Resolve explicit seeds or reproduce the existing random-seed protocol."""
    if seeds is not None:
        resolved = []
        for seed in seeds:
            if isinstance(seed, bool) or int(seed) != seed or int(seed) < 0:
                raise ValueError("seeds must contain only nonnegative integers")
            resolved.append(int(seed))
        if not resolved:
            raise ValueError("seeds must not be empty")
        if len(set(resolved)) != len(resolved):
            raise ValueError("seeds must not contain duplicates")
        return tuple(resolved)
    if isinstance(k_seeds, bool) or int(k_seeds) != k_seeds or int(k_seeds) <= 0:
        raise ValueError("k_seeds must be a positive integer")
    return tuple(
        int(seed)
        for seed in np.random.default_rng(master_seed).integers(
            0, 100_000, size=int(k_seeds)
        )
    )


def sensitivity_key(window_size: int, update_period: int) -> str:
    """Return a stable key for one Cartesian-grid configuration."""
    return f"window_{int(window_size)}__ts_{int(update_period)}"


def sensitivity_result_filename(window_size: int, update_period: int, seed: int) -> str:
    """Return the cache filename for one seed and grid point."""
    return (
        f"adaptnc_sensitivity_window_{int(window_size)}"
        f"_ts_{int(update_period)}_seed_{int(seed)}.json"
    )


def _rolling_coverage(covered: np.ndarray, window: int) -> np.ndarray:
    if covered.size == 0:
        return np.array([], dtype=float)
    effective_window = min(window, covered.size)
    kernel = np.full(effective_window, 1.0 / effective_window)
    return np.convolve(covered.astype(float), kernel, mode="valid")


def summarize_sensitivity_result(
    result: dict,
    *,
    delta: float,
    local_coverage_window: int = DEFAULT_LOCAL_COVERAGE_WINDOW,
) -> dict:
    """Reduce a full AdaptNC trajectory to sensitivity-analysis metrics."""
    if local_coverage_window <= 0:
        raise ValueError("local_coverage_window must be positive")
    covered = np.asarray(result["covered"], dtype=bool)
    thresholds = np.asarray(
        result.get("prediction_thresholds", result["thresholds"]), dtype=float
    )
    volumes = np.asarray(
        result.get("prediction_volumes", result["volumes"]), dtype=float
    )
    if not (covered.shape == thresholds.shape == volumes.shape):
        raise ValueError("covered, prediction thresholds, and volumes must align")

    local_coverage = _rolling_coverage(covered, local_coverage_window)
    finite_volumes = volumes[np.isfinite(volumes)]
    vacuous = np.isinf(thresholds) | np.isinf(volumes)
    effective_sample_sizes = np.asarray(
        result.get("score_weight_effective_sample_sizes", []), dtype=float
    )
    final_coverage = float(np.mean(covered)) if covered.size else np.nan
    return {
        "final_coverage": final_coverage,
        "absolute_coverage_error": abs(final_coverage - float(delta)),
        "mean_local_coverage": (
            float(np.mean(local_coverage)) if local_coverage.size else np.nan
        ),
        "minimum_local_coverage": (
            float(np.min(local_coverage)) if local_coverage.size else np.nan
        ),
        "mean_finite_volume": (
            float(np.mean(finite_volumes)) if finite_volumes.size else np.nan
        ),
        "median_finite_volume": (
            float(np.median(finite_volumes)) if finite_volumes.size else np.nan
        ),
        "vacuous_timesteps": int(np.sum(vacuous)),
        "vacuous_fraction": float(np.mean(vacuous)) if vacuous.size else np.nan,
        "runtime": float(result["runtime"]),
        "step_mean_ms": float(result["step_mean_ms"]),
        "mean_score_weight_effective_sample_size": (
            float(np.mean(effective_sample_sizes))
            if effective_sample_sizes.size
            else np.nan
        ),
        "minimum_score_weight_effective_sample_size": (
            float(np.min(effective_sample_sizes))
            if effective_sample_sizes.size
            else np.nan
        ),
    }


def valid_sensitivity_cache(
    payload: dict,
    *,
    common_run_signature: str,
    seed: int,
    delta: float,
    window_size: int,
    update_period: int,
    local_coverage_window: int,
    score_memory_rho: float,
) -> bool:
    """Whether one compact grid-point cache has the requested semantics."""
    params = payload.get("sensitivity_params", {})
    metrics = payload.get("metrics", {})
    return (
        payload.get("common_run_signature") == common_run_signature
        and payload.get("sensitivity_implementation_version")
        == ADAPTNC_SENSITIVITY_IMPLEMENTATION_VERSION
        and payload.get("method_params", {}).get("implementation_version")
        == ADAPTNC_IMPLEMENTATION_VERSION
        and payload.get("method_params", {}).get(
            "history_weighting_implementation_version"
        )
        == HISTORY_WEIGHTING_IMPLEMENTATION_VERSION
        and int(payload.get("seed", -1)) == int(seed)
        and float(params.get("delta", np.nan)) == float(delta)
        and int(params.get("window_size", -1)) == int(window_size)
        and int(params.get("update_period", -1)) == int(update_period)
        and int(params.get("local_coverage_window", -1)) == int(local_coverage_window)
        and float(params.get("score_memory_rho", np.nan)) == float(score_memory_rho)
        and bool(params.get("replay")) is True
        and all(metric in metrics for metric in SENSITIVITY_METRICS)
    )


def ensure_sensitivity_result(
    output_dir,
    *,
    common_payload: dict,
    seed: int,
    X_stream,
    residuals,
    calibration_data,
    delta: float,
    window_size: int,
    update_period: int,
    local_coverage_window: int = DEFAULT_LOCAL_COVERAGE_WINDOW,
    score_memory_rho: float = DEFAULT_SCORE_MEMORY_RHO,
    progress: bool = False,
    verbose: bool = False,
) -> dict:
    """Load or run one standard-AdaptNC sensitivity grid point."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / sensitivity_result_filename(window_size, update_period, seed)
    common_run_signature = common_payload["common_run_signature"]
    if path.exists():
        with open(path) as file:
            cached = json.load(file)
        if valid_sensitivity_cache(
            cached,
            common_run_signature=common_run_signature,
            seed=seed,
            delta=delta,
            window_size=window_size,
            update_period=update_period,
            local_coverage_window=local_coverage_window,
            score_memory_rho=score_memory_rho,
        ):
            print(f"  loaded {path.name}")
            return cached

    print(f"  running AdaptNC window_size={window_size}, t_s={update_period}")
    result = run_adaptnc(
        X_stream,
        residuals,
        calibration_data,
        delta=delta,
        replay=True,
        window_size=window_size,
        update_period=update_period,
        score_memory_rho=score_memory_rho,
        progress=progress,
        verbose=verbose,
    )
    payload = {
        **common_payload,
        "sensitivity_implementation_version": (
            ADAPTNC_SENSITIVITY_IMPLEMENTATION_VERSION
        ),
        "sensitivity_params": {
            "delta": float(delta),
            "window_size": int(window_size),
            "update_period": int(update_period),
            "score_update_frequency_name": "t_s",
            "local_coverage_window": int(local_coverage_window),
            "score_memory_rho": float(score_memory_rho),
            "replay": True,
        },
        "method_params": result["params"],
        "metrics": summarize_sensitivity_result(
            result,
            delta=delta,
            local_coverage_window=local_coverage_window,
        ),
    }
    save_json(path, payload)
    return payload


def run_sensitivity_grid(
    output_dir,
    *,
    common_payload: dict,
    seed: int,
    X_stream,
    residuals,
    calibration_data,
    delta: float,
    window_sizes: Sequence[int] = DEFAULT_SENSITIVITY_WINDOW_SIZES,
    update_periods: Sequence[int] = DEFAULT_SENSITIVITY_UPDATE_PERIODS,
    local_coverage_window: int = DEFAULT_LOCAL_COVERAGE_WINDOW,
    score_memory_rho: float = DEFAULT_SCORE_MEMORY_RHO,
    progress: bool = False,
    max_workers: int = 1,
) -> list[dict]:
    """Run the Cartesian grid, optionally in independent worker processes."""
    window_sizes = validate_sensitivity_grid(window_sizes, "window_sizes")
    update_periods = validate_sensitivity_grid(update_periods, "update_periods")
    max_workers = validate_sensitivity_jobs(max_workers)
    jobs = [
        (
            index,
            {
                "output_dir": output_dir,
                "common_payload": common_payload,
                "seed": seed,
                "X_stream": X_stream,
                "residuals": residuals,
                "calibration_data": calibration_data,
                "delta": delta,
                "window_size": window_size,
                "update_period": update_period,
                "local_coverage_window": local_coverage_window,
                "score_memory_rho": score_memory_rho,
                "progress": progress,
            },
        )
        for index, (window_size, update_period) in enumerate(
            (window_size, update_period)
            for window_size in window_sizes
            for update_period in update_periods
        )
    ]
    if max_workers == 1 or len(jobs) == 1:
        try:
            return [ensure_sensitivity_result(**job) for _, job in jobs]
        except KeyboardInterrupt:
            print("\nInterrupted; the sensitivity runner has stopped.")
            raise SystemExit(130) from None

    records = [None] * len(jobs)
    worker_pool = _create_sensitivity_worker_pool(min(max_workers, len(jobs)))
    try:
        for index, record in worker_pool.imap_unordered(
            _execute_sensitivity_job,
            jobs,
        ):
            records[index] = record
    except KeyboardInterrupt:
        _terminate_sensitivity_worker_pool(worker_pool)
        print("\nInterrupted; all sensitivity workers have been terminated.")
        raise SystemExit(130) from None
    except BaseException:
        _terminate_sensitivity_worker_pool(worker_pool)
        raise
    else:
        worker_pool.close()
        worker_pool.join()
    return records


def _ignore_sigint_in_sensitivity_worker() -> None:
    """Leave Ctrl-C handling to the parent process that owns the worker pool."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _create_sensitivity_worker_pool(max_workers: int):
    """Create a spawn-based pool for independent sensitivity configurations."""
    return multiprocessing.get_context("spawn").Pool(
        processes=max_workers,
        initializer=_ignore_sigint_in_sensitivity_worker,
    )


def _terminate_sensitivity_worker_pool(worker_pool) -> None:
    """Terminate and reap every worker without allowing a second Ctrl-C race."""
    previous_sigint_handler = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        worker_pool.terminate()
        worker_pool.join()
    finally:
        signal.signal(signal.SIGINT, previous_sigint_handler)


def _execute_sensitivity_job(indexed_job):
    """Run one picklable grid job and retain deterministic Cartesian ordering."""
    index, job = indexed_job
    return index, ensure_sensitivity_result(**job)


def aggregate_sensitivity_results(
    records: Iterable[dict],
    *,
    window_sizes: Sequence[int],
    update_periods: Sequence[int],
    seeds: Sequence[int],
    local_coverage_window: int,
) -> dict:
    """Aggregate compact per-seed sensitivity records by grid point."""
    records = list(records)
    window_sizes = validate_sensitivity_grid(window_sizes, "window_sizes")
    update_periods = validate_sensitivity_grid(update_periods, "update_periods")
    expected_seeds = {int(seed) for seed in seeds}
    if len(expected_seeds) != len(seeds):
        raise ValueError("seeds must not contain duplicates")
    grouped = {
        sensitivity_key(window_size, update_period): []
        for window_size in window_sizes
        for update_period in update_periods
    }
    for record in records:
        params = record["sensitivity_params"]
        key = sensitivity_key(params["window_size"], params["update_period"])
        if key not in grouped:
            raise ValueError(f"record has unexpected sensitivity configuration: {key}")
        grouped[key].append(record)

    aggregated = {}
    for window_size in window_sizes:
        for update_period in update_periods:
            key = sensitivity_key(window_size, update_period)
            group = grouped[key]
            group_seeds = [int(record["seed"]) for record in group]
            if len(group_seeds) != len(set(group_seeds)):
                raise ValueError(f"duplicate seed records available for {key}")
            if set(group_seeds) != expected_seeds:
                raise ValueError(f"records for {key} do not match requested seeds")
            entry = {
                "window_size": window_size,
                "update_period": update_period,
                "num_seeds": len(group),
            }
            for metric in SENSITIVITY_METRICS:
                values = np.asarray(
                    [record["metrics"][metric] for record in group], dtype=float
                )
                finite = values[np.isfinite(values)]
                entry[f"{metric}_mean"] = (
                    float(np.mean(finite)) if finite.size else np.nan
                )
                entry[f"{metric}_std"] = (
                    float(np.std(finite)) if finite.size else np.nan
                )
            aggregated[key] = entry

    delta_values = {float(record["sensitivity_params"]["delta"]) for record in records}
    rho_values = {
        float(record["sensitivity_params"]["score_memory_rho"]) for record in records
    }
    case_studies = {record["common_run_manifest"]["case_study"] for record in records}
    if len(delta_values) != 1 or len(rho_values) != 1 or len(case_studies) != 1:
        raise ValueError("sensitivity records have inconsistent experiment metadata")
    delta = delta_values.pop()
    return {
        "sensitivity_implementation_version": (
            ADAPTNC_SENSITIVITY_IMPLEMENTATION_VERSION
        ),
        "window_sizes": list(window_sizes),
        "update_periods": list(update_periods),
        "score_update_frequency_name": "t_s",
        "local_coverage_window": int(local_coverage_window),
        "case_study": case_studies.pop(),
        "delta": delta,
        "target_coverage": delta,
        "score_memory_rho": rho_values.pop(),
        "seeds": [int(seed) for seed in seeds],
        "num_seeds": len(seeds),
        "grid": aggregated,
    }


def select_adaptnc_hyperparameters(summary: dict) -> dict:
    """Select ``(window_size, t_s)`` by aggregate target-coverage error.

    The primary objective is
    ``abs(mean_seed_coverage - target_coverage)``. Exact objective ties are
    resolved by lower mean finite volume, then smaller window size and
    smaller ``t_s``. Nonfinite volumes sort after finite volumes.
    """
    target_coverage = float(summary["target_coverage"])
    seeds = [int(seed) for seed in summary["seeds"]]
    if not seeds:
        raise ValueError("selection summary must contain at least one seed")
    ranking = []
    for key, entry in summary["grid"].items():
        actual_coverage = float(entry["final_coverage_mean"])
        coverage_std = float(entry["final_coverage_std"])
        if not np.isfinite(actual_coverage) or not np.isfinite(coverage_std):
            raise ValueError(f"configuration {key} has nonfinite coverage statistics")
        signed_difference = actual_coverage - target_coverage
        ranking.append(
            {
                "configuration": key,
                "window_size": int(entry["window_size"]),
                "update_period": int(entry["update_period"]),
                "t_s": int(entry["update_period"]),
                "target_coverage": target_coverage,
                "mean_actual_coverage": actual_coverage,
                "actual_coverage_std": coverage_std,
                "coverage_minus_target": signed_difference,
                "absolute_coverage_difference": abs(signed_difference),
                "mean_seed_absolute_coverage_difference": float(
                    entry["absolute_coverage_error_mean"]
                ),
                "mean_finite_volume": float(entry["mean_finite_volume_mean"]),
                "vacuous_fraction": float(entry["vacuous_fraction_mean"]),
                "runtime": float(entry["runtime_mean"]),
            }
        )
    if not ranking:
        raise ValueError("selection summary has no grid configurations")
    ranking.sort(
        key=lambda entry: (
            entry["absolute_coverage_difference"],
            entry["mean_finite_volume"]
            if np.isfinite(entry["mean_finite_volume"])
            else np.inf,
            entry["window_size"],
            entry["update_period"],
        )
    )
    for rank, entry in enumerate(ranking, start=1):
        entry["rank"] = rank
    return {
        "selection_implementation_version": (ADAPTNC_SELECTION_IMPLEMENTATION_VERSION),
        "selection_method": "grid_search",
        "selection_objective": (
            "absolute_difference_between_target_and_mean_actual_coverage"
        ),
        "selection_scope": "per_case_study",
        "tie_breaking": "lower_mean_finite_volume_then_smaller_window_size_then_smaller_t_s",
        "case_study": summary["case_study"],
        "delta": float(summary["delta"]),
        "target_coverage": target_coverage,
        "selection_seeds": seeds,
        "num_selection_seeds": len(seeds),
        "window_sizes": [int(value) for value in summary["window_sizes"]],
        "update_periods": [int(value) for value in summary["update_periods"]],
        "selected": ranking[0],
        "ranking": ranking,
    }
