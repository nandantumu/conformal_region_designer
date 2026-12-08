"""Shared helpers for conformal comparison scripts (run/plot).

Includes:
- DEFAULT_GAMMAS grid
- run_adaptnc / run_dtaci / run_splitcp / run_sfogd / run_saocp helpers
- JSON helpers (save_json, json_default)
- load_json_arrays to reload arrays from JSON outputs
"""

from __future__ import annotations

from pathlib import Path
import hashlib
import json
import multiprocessing
import os
import signal
import subprocess
import tempfile
import time
import numpy as np

from conformal_region_designer.online.adaptnc import (
    HISTORY_WEIGHTING_IMPLEMENTATION_VERSION,
    AdaptNC,
    compute_ratio_preserving_score_memory_rates,
)
from conformal_region_designer.online.aci_baselines import (
    ACI_GAMMAS,
    ACI_IMPLEMENTATION_VERSION,
    ComparisonDtACI,
    FixedACI,
    gamma_key,
    gamma_slug,
)
from conformal_region_designer.online.quantile_baselines import SAOCP, ScaleFreeOGD
from conformal_region_designer.utils.conformal import conformal_threshold, conformalized_quantile

from tqdm.auto import tqdm, trange


def get_git_commit() -> str:
    """Return the current HEAD commit hash, or 'unknown' if not in a git repo."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


DEFAULT_GAMMAS = list(ACI_GAMMAS)
DEFAULT_SCORE_MEMORY_RHO = 1.0

ONLINE_BASELINE_SUMMARY_FIELDS = {
    method: {
        f"{method}_final_coverage",
        f"{method}_final_threshold",
        f"{method}_mean_volume",
        f"{method}_runtime",
        f"{method}_step_mean_ms",
        f"{method}_inf_thresholds",
    }
    for method in ("sfogd", "saocp")
}
ADDITIONAL_BASELINE_METHOD = "adaptnc_uniform"
ACI_SUMMARY_PREFIXES = {
    gamma_key(gamma): f"aci_gamma_{gamma_slug(gamma)}" for gamma in DEFAULT_GAMMAS
}
STANDARD_SUMMARY_SUFFIXES = (
    "final_coverage",
    "final_threshold",
    "mean_volume",
    "runtime",
    "step_mean_ms",
    "inf_thresholds",
)
COMMON_RUN_MANIFEST_VERSION = "comparison_inputs_coverage_v2"
ONLINE_QUANTILE_IMPLEMENTATION_VERSIONS = {
    "SF-OGD": "sfogd_post_update_v1",
    "SAOCP": "saocp_post_update_v1",
}
ADAPTNC_IMPLEMENTATION_VERSION = "adaptnc_leakage_free_weight_transfer_v1"
ONLINE_PROTOCOL_METADATA = {
    "online_protocol": "predict_observe_evaluate_update",
    "coverage_timing": "pre_update_prediction",
    "threshold_timing": "post_update",
    "score_update_effective": "next_prediction",
}


def json_default(obj):
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def save_json(path: Path, payload: dict):
    """Atomically replace a JSON result after fully serializing it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(payload, temporary, indent=2, default=json_default)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise
    print(f"Saved: {path}")


def _array_identity(array) -> dict:
    """Return a stable identity for the exact array supplied to a run."""
    value = np.asarray(array)
    contiguous = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(contiguous.dtype.str.encode("utf-8"))
    digest.update(json.dumps(contiguous.shape).encode("utf-8"))
    digest.update(contiguous.tobytes(order="C"))
    return {
        "sha256": digest.hexdigest(),
        "shape": list(contiguous.shape),
        "dtype": contiguous.dtype.str,
    }


def build_common_run_manifest(
    *,
    case_study: str,
    seed: int,
    delta: float,
    evaluation_residuals,
    calibration_residuals,
    evaluation_config: dict,
    window_size: int | None,
) -> dict:
    """Build the shared experiment identity used by cache repair."""
    evaluation_residuals = np.asarray(evaluation_residuals)
    calibration_residuals = np.asarray(calibration_residuals)
    manifest = {
        "manifest_version": COMMON_RUN_MANIFEST_VERSION,
        "case_study": str(case_study),
        "seed": int(seed),
        "delta": float(delta),
        "evaluation_length": int(len(evaluation_residuals)),
        "calibration_length": int(len(calibration_residuals)),
        "evaluation_config": evaluation_config,
        "window_size": None if window_size is None else int(window_size),
        "evaluation_residuals": _array_identity(evaluation_residuals),
        "calibration_residuals": _array_identity(calibration_residuals),
    }
    canonical = json.dumps(
        manifest, sort_keys=True, separators=(",", ":"), default=json_default
    )
    return {
        "common_run_manifest": manifest,
        "common_run_signature": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
    }


def require_compatible_common_run(cached_payload: dict, current_payload: dict) -> None:
    """Reject cache repair unless the complete shared-input signature matches."""
    cached_signature = cached_payload.get("common_run_signature")
    current_signature = current_payload.get("common_run_signature")
    if cached_signature is None:
        raise ValueError(
            "The existing result directory has no common run signature, so its "
            "residual identity cannot be established safely. Use a new output "
            "directory or explicitly perform a full recomputation."
        )
    if cached_signature != current_signature:
        raise ValueError(
            "The existing result directory belongs to an incompatible experiment "
            "configuration. Use a new output directory or explicitly perform a "
            "full recomputation; cache repair will not mix these results."
        )


def require_compatible_cache_directory(
    cached_summary: dict | None,
    output_dir,
    filename_suffix: str,
    current_payload: dict,
) -> None:
    """Verify every existing result artifact before attempting cache repair."""
    if cached_summary is not None:
        require_compatible_common_run(cached_summary, current_payload)

    output_dir = Path(output_dir)
    for path in output_dir.glob(f"*results{filename_suffix}.json"):
        with open(path) as result_file:
            cached_result = json.load(result_file)
        try:
            require_compatible_common_run(cached_result, current_payload)
        except ValueError as error:
            raise ValueError(f"{path.name}: {error}") from error


def _common_signature_matches(result: dict, expected_signature: str | None) -> bool:
    return (
        expected_signature is None
        or result.get("common_run_signature") == expected_signature
    )


def run_adaptnc(
    X_stream,
    residuals,
    calibration_data,
    delta=0.9,
    replay=True,
    gamma_candidates=None,
    window_size=100,
    update_period=20,
    bw_factor=9.0,
    uniform_window_weights=False,
    score_memory_rho=DEFAULT_SCORE_MEMORY_RHO,
    score_fn=lambda x, y: float(np.linalg.norm(y)),
    verbose=False,
    progress=False,
):
    """
    Run AdaptNC algorithm on residual stream.

    Args:
        X_stream: Input feature stream (T, ...)
        residuals: Residual stream (T, 2)
        calibration_data: List of (x, residual) tuples for calibration
        delta: Target coverage
        replay: Whether to replay DtACI on recent window when refitting
        gamma_candidates: List of gamma values for expert aggregation
        window_size: Size of sliding window
        update_period: How often to refit the conformal region
        bw_factor: Bandwidth factor for density estimation
        uniform_window_weights: Fit score shapes on only the latest
            ``window_size`` observations with normalized equal weights.
        score_memory_rho: Common ratio-preserving scale for score-memory rates.
        score_fn: Non-conformity score function
        verbose: Whether to print progress information
        progress: Whether to show progress bar (requires tqdm)

    Returns:
        dict with thresholds, coverage, volumes, expert_weights, covered, runtime, params
    """
    if verbose:
        print(f"Running AdaptNC (replay={replay})...")

    start_time = time.perf_counter()
    if gamma_candidates is None:
        gamma_candidates = DEFAULT_GAMMAS

    adapt_nc = AdaptNC(
        delta=delta,
        gamma_candidates=gamma_candidates,
        window_size=window_size,
        update_period=update_period,
        initial_threshold=None,
        calibration_data=calibration_data,
        bw_factor=bw_factor,
        uniform_window_weights=uniform_window_weights,
        score_memory_rho=score_memory_rho,
    )

    T = len(residuals)
    thresholds = np.zeros(T)
    prediction_thresholds = np.zeros(T)
    volumes = np.zeros(T)
    prediction_volumes = np.zeros(T)
    covered = np.zeros(T, dtype=bool)
    expert_weights = np.zeros((T, len(adapt_nc.gamma_candidates)))

    iterator = trange(T, desc=f"AdaptNC (replay={replay})") if progress else range(T)

    observe_total_time = 0.0
    volume_total_time = 0.0
    observe_times = np.zeros(T)
    volume_times = np.zeros(T)
    dtaci_score_history_lengths = np.zeros(T, dtype=int)

    for t in iterator:
        _t0 = time.perf_counter()
        prediction = adapt_nc.prepare_prediction(X_stream[t])
        prediction_thresholds[t] = prediction.threshold
        prediction_volumes[t] = float(prediction.volume)
        prediction_covered = prediction.contains(X_stream[t], residuals[t])
        updated_covered = adapt_nc.update(
            X_stream[t], residuals[t], prediction, replay=replay
        )
        if bool(updated_covered) != bool(prediction_covered):
            raise RuntimeError(
                "AdaptNC cached prediction coverage changed during update"
            )
        covered[t] = prediction_covered
        _t1 = time.perf_counter()
        observe_times[t] = _t1 - _t0
        observe_total_time += observe_times[t]
        thresholds[t] = adapt_nc.dtaci.current_threshold
        _v0 = time.perf_counter()
        volumes[t] = adapt_nc.current_pcr.volume()
        _v1 = time.perf_counter()
        volume_times[t] = _v1 - _v0
        volume_total_time += volume_times[t]
        expert_weights[t] = adapt_nc.dtaci.normalized_expert_weights
        dtaci_score_history_lengths[t] = len(adapt_nc.dtaci.score_history)

    coverage = np.cumsum(covered) / np.arange(1, T + 1)
    runtime = time.perf_counter() - start_time
    step_mean_ms = runtime / T * 1e3 if T > 0 else 0.0

    fast_path_time = adapt_nc.fast_path_time
    slow_path_time = adapt_nc.slow_path_time
    fast_path_count = adapt_nc.fast_path_count
    slow_path_count = adapt_nc.slow_path_count
    coverage_eval_time = adapt_nc.coverage_eval_time
    coverage_eval_count = adapt_nc.coverage_eval_count
    fast_path_mean = fast_path_time / fast_path_count if fast_path_count > 0 else 0.0
    slow_path_mean = slow_path_time / slow_path_count if slow_path_count > 0 else 0.0
    observe_mean_ms = observe_total_time / T * 1e3 if T > 0 else 0.0
    volume_mean_ms = volume_total_time / T * 1e3 if T > 0 else 0.0
    coverage_eval_mean_ms = (
        coverage_eval_time / coverage_eval_count * 1e3
        if coverage_eval_count > 0
        else 0.0
    )
    slow_refit_mean_ms = (
        adapt_nc.slow_refit_time / slow_path_count * 1e3 if slow_path_count > 0 else 0.0
    )
    slow_dtaci_update_mean_ms = (
        adapt_nc.slow_dtaci_update_time / slow_path_count * 1e3
        if slow_path_count > 0
        else 0.0
    )
    slow_shape_adjust_mean_ms = (
        adapt_nc.slow_shape_adjust_time / slow_path_count * 1e3
        if slow_path_count > 0
        else 0.0
    )
    mean_dtaci_score_history_length = (
        adapt_nc.dtaci_score_history_length_total
        / adapt_nc.dtaci_score_history_length_count
        if adapt_nc.dtaci_score_history_length_count > 0
        else 0.0
    )
    mean_refit_input_points = (
        adapt_nc.slow_refit_input_points_total / slow_path_count
        if slow_path_count > 0
        else 0.0
    )
    mean_dtaci_update_points = (
        adapt_nc.slow_dtaci_update_points_total / slow_path_count
        if slow_path_count > 0
        else 0.0
    )
    mean_replay_calibration_points = (
        adapt_nc.slow_replay_calibration_points_total / slow_path_count
        if slow_path_count > 0
        else 0.0
    )
    mean_region_density_points = (
        adapt_nc.region_density_points_total / slow_path_count
        if slow_path_count > 0
        else 0.0
    )
    mean_region_cluster_count = (
        adapt_nc.region_cluster_count_total / slow_path_count
        if slow_path_count > 0
        else 0.0
    )
    mean_region_shape_count = (
        adapt_nc.region_shape_count_total / slow_path_count
        if slow_path_count > 0
        else 0.0
    )

    if verbose:
        print(f"  Final threshold: {thresholds[-1]:.4f}")
        print(f"  Overall coverage: {coverage[-1]:.2%}")
        print(f"  Runtime: {runtime:.2f} seconds")
        print(
            f"  Coverage eval: {coverage_eval_time:.3f}s total, {coverage_eval_mean_ms:.3f}ms/call"
        )
        print(
            f"  Observe total: {observe_total_time:.3f}s total, {observe_mean_ms:.3f}ms/call"
        )
        print(
            f"  Volume total: {volume_total_time:.3f}s total, {volume_mean_ms:.3f}ms/call"
        )
        print(
            f"  Fast path: {fast_path_time:.3f}s total, {fast_path_count} calls, {fast_path_mean * 1e3:.3f}ms/call"
        )
        print(
            f"  Slow path: {slow_path_time:.3f}s total, {slow_path_count} calls, {slow_path_mean * 1e3:.3f}ms/call"
        )
        print(
            f"  Slow refit: {adapt_nc.slow_refit_time:.3f}s total, {slow_refit_mean_ms:.3f}ms/slow-call"
        )
        print(
            f"  Slow DtACI update: {adapt_nc.slow_dtaci_update_time:.3f}s total, {slow_dtaci_update_mean_ms:.3f}ms/slow-call"
        )
        print(
            f"  Slow shape adjust: {adapt_nc.slow_shape_adjust_time:.3f}s total, {slow_shape_adjust_mean_ms:.3f}ms/slow-call"
        )

    return {
        "thresholds": thresholds,
        "prediction_thresholds": prediction_thresholds,
        "coverage": coverage,
        "volumes": volumes,
        "prediction_volumes": prediction_volumes,
        "expert_weights": expert_weights,
        "covered": covered,
        "runtime": runtime,
        "step_mean_ms": step_mean_ms,
        "observe_times": observe_times,
        "observe_total_time": observe_total_time,
        "observe_mean_ms": observe_mean_ms,
        "volume_times": volume_times,
        "volume_total_time": volume_total_time,
        "volume_mean_ms": volume_mean_ms,
        "dtaci_score_history_lengths": dtaci_score_history_lengths,
        "score_weight_update_times": np.asarray(
            adapt_nc.score_weight_update_times, dtype=int
        ),
        "score_weight_effective_sample_sizes": np.asarray(
            adapt_nc.score_weight_effective_sample_sizes, dtype=float
        ),
        "score_weight_maxima": np.asarray(adapt_nc.score_weight_maxima, dtype=float),
        "score_weight_history_lengths": np.asarray(
            adapt_nc.score_weight_history_lengths, dtype=int
        ),
        "mean_dtaci_score_history_length": mean_dtaci_score_history_length,
        "coverage_eval_time": coverage_eval_time,
        "coverage_eval_count": coverage_eval_count,
        "coverage_eval_mean_ms": coverage_eval_mean_ms,
        "fast_path_time": fast_path_time,
        "slow_path_time": slow_path_time,
        "fast_path_count": fast_path_count,
        "slow_path_count": slow_path_count,
        "fast_path_mean_ms": fast_path_mean * 1e3,
        "slow_path_mean_ms": slow_path_mean * 1e3,
        "slow_refit_time": adapt_nc.slow_refit_time,
        "slow_dtaci_update_time": adapt_nc.slow_dtaci_update_time,
        "slow_shape_adjust_time": adapt_nc.slow_shape_adjust_time,
        "slow_refit_mean_ms": slow_refit_mean_ms,
        "slow_dtaci_update_mean_ms": slow_dtaci_update_mean_ms,
        "slow_shape_adjust_mean_ms": slow_shape_adjust_mean_ms,
        "mean_refit_input_points": mean_refit_input_points,
        "mean_dtaci_update_points": mean_dtaci_update_points,
        "mean_replay_calibration_points": mean_replay_calibration_points,
        "region_de_fit_time": adapt_nc.region_de_fit_time,
        "region_density_generate_time": adapt_nc.region_density_generate_time,
        "region_cluster_fit_time": adapt_nc.region_cluster_fit_time,
        "region_cluster_generate_time": adapt_nc.region_cluster_generate_time,
        "region_shape_fit_time": adapt_nc.region_shape_fit_time,
        "region_score_normalization_time": adapt_nc.region_score_normalization_time,
        "region_kde_fit_time": adapt_nc.region_kde_fit_time,
        "region_kde_resample_time": adapt_nc.region_kde_resample_time,
        "region_kde_evaluate_time": adapt_nc.region_kde_evaluate_time,
        "region_kde_threshold_time": adapt_nc.region_kde_threshold_time,
        "region_kde_filter_time": adapt_nc.region_kde_filter_time,
        "mean_region_density_points": mean_region_density_points,
        "mean_region_cluster_count": mean_region_cluster_count,
        "mean_region_shape_count": mean_region_shape_count,
        "params": {
            "delta": delta,
            "gamma_candidates": gamma_candidates,
            "window_size": window_size,
            "update_period": update_period,
            "bw_factor": bw_factor,
            "replay": replay,
            "uniform_window_weights": bool(uniform_window_weights),
            "historical_weighting": (
                "uniform_window_equal_weights"
                if uniform_window_weights
                else "ratio_preserving_normalized_geometric_mixture"
            ),
            "score_memory_rho": float(score_memory_rho),
            "score_memory_rates": adapt_nc.score_memory_rates.tolist(),
            "score_memory_rate_mapping": "rho_times_gamma_over_gamma_max",
            "history_kernel_normalization": (
                "not_applicable_uniform_window"
                if uniform_window_weights
                else "per_expert_before_mixing"
            ),
            "history_weighting_implementation_version": (
                "uniform_window_v1"
                if uniform_window_weights
                else HISTORY_WEIGHTING_IMPLEMENTATION_VERSION
            ),
            **ONLINE_PROTOCOL_METADATA,
            "prediction_threshold_timing": "pre_update",
            "prediction_volume_timing": "pre_update",
            "step_timing_scope": "constructor_calibration_and_online",
            "implementation_version": ADAPTNC_IMPLEMENTATION_VERSION,
        },
    }


def run_dtaci(
    X_stream,
    residuals,
    calibration_data,
    delta=0.9,
    window_size=100,
    gamma_candidates=None,
    score_fn=lambda x, y: float(np.linalg.norm(y)),
    verbose=False,
    progress=False,
):
    """Run corrected comparison-only DtACI on a scalar residual-score stream.

    Args:
        X_stream: Input feature stream (T, ...)
        residuals: Residual stream (T, 2)
        calibration_data: List of (x, residual) tuples for calibration
        delta: Target coverage
        window_size: Size of sliding window
        gamma_candidates: List of gamma values for expert aggregation
        score_fn: Non-conformity score function
        verbose: Whether to print progress information
        progress: Whether to show progress bar (requires tqdm)

    Returns:
        dict with thresholds, coverage, volumes, expert_weights, covered, runtime, params
    """
    if gamma_candidates is None:
        gamma_candidates = DEFAULT_GAMMAS
    calibration_start = time.perf_counter()
    calibration_scores = [float(score_fn(x, z)) for x, z in calibration_data]
    dtaci = ComparisonDtACI(
        calibration_scores=calibration_scores,
        delta=delta,
        gamma_candidates=gamma_candidates,
        window_size=window_size,
    )
    initialization_time = time.perf_counter() - calibration_start
    if verbose:
        print("Running DtACI...")

    T = len(residuals)
    thresholds = np.zeros(T, dtype=float)
    prediction_thresholds = np.zeros(T, dtype=float)
    volumes = np.zeros(T, dtype=float)
    prediction_volumes = np.zeros(T, dtype=float)
    covered = np.zeros(T, dtype=bool)
    expert_weights = np.zeros((T, len(dtaci.gamma_candidates)))
    miscoverage_rates = np.zeros(T, dtype=float)

    iterator = trange(T, desc="DtACI") if progress else range(T)
    step_total_time = 0.0
    score_history_lengths = np.zeros(T, dtype=int)
    for t in iterator:
        step_start = time.perf_counter()
        score_start = time.perf_counter()
        score = float(score_fn(X_stream[t], residuals[t]))
        dtaci.score_eval_time += time.perf_counter() - score_start
        threshold = dtaci.current_threshold
        prediction_thresholds[t] = threshold
        prediction_volumes[t] = np.pi * threshold**2
        miscoverage_rates[t] = dtaci.current_miscoverage_rate_t
        covered[t] = score <= threshold
        if dtaci.observe(score) != covered[t]:
            raise RuntimeError("DtACI prediction and update coverage events diverged")
        thresholds[t] = dtaci.current_threshold
        volumes[t] = np.pi * thresholds[t] ** 2
        step_total_time += time.perf_counter() - step_start
        score_history_lengths[t] = len(dtaci.score_history)
        expert_weights[t] = dtaci.p_t.copy()

    coverage = (
        np.cumsum(covered) / np.arange(1, T + 1) if T else np.asarray([], dtype=float)
    )
    runtime = step_total_time
    step_mean_ms = step_total_time / T * 1000 if T > 0 else 0.0
    score_eval_mean_ms = (
        dtaci.score_eval_time / dtaci.observe_call_count * 1e3
        if dtaci.observe_call_count > 0
        else 0.0
    )
    beta_compute_mean_ms = (
        dtaci.beta_compute_time / dtaci.observe_call_count * 1e3
        if dtaci.observe_call_count > 0
        else 0.0
    )
    expert_update_mean_ms = (
        dtaci.expert_update_time / dtaci.observe_call_count * 1e3
        if dtaci.observe_call_count > 0
        else 0.0
    )
    threshold_quantile_mean_ms = (
        dtaci.threshold_quantile_time / dtaci.observe_call_count * 1e3
        if dtaci.observe_call_count > 0
        else 0.0
    )
    mean_score_history_length = (
        dtaci.score_history_length_total / dtaci.observe_call_count
        if dtaci.observe_call_count > 0
        else 0.0
    )

    if verbose:
        final_threshold = thresholds[-1] if T else dtaci.current_threshold
        final_coverage = coverage[-1] if T else np.nan
        print(f"  Final post-update threshold: {final_threshold:.4f}")
        print(f"  Overall coverage: {final_coverage:.2%}")
        print(f"  Runtime: {runtime:.2f} seconds")
        print(f"  Mean step time: {step_mean_ms:.4f} ms/call")
        print(
            f"  Score eval: {dtaci.score_eval_time:.3f}s total, {score_eval_mean_ms:.4f} ms/call"
        )
        print(
            f"  Beta compute: {dtaci.beta_compute_time:.3f}s total, {beta_compute_mean_ms:.4f} ms/call"
        )
        print(
            f"  Expert update: {dtaci.expert_update_time:.3f}s total, {expert_update_mean_ms:.4f} ms/call"
        )
        print(
            f"  Threshold quantile: {dtaci.threshold_quantile_time:.3f}s total, {threshold_quantile_mean_ms:.4f} ms/call"
        )

    return {
        "thresholds": thresholds,
        "prediction_thresholds": prediction_thresholds,
        "prediction_volumes": prediction_volumes,
        "coverage": coverage,
        "volumes": volumes,
        "expert_weights": expert_weights,
        "covered": covered,
        "runtime": runtime,
        "step_mean_ms": step_mean_ms,
        "miscoverage_rates": miscoverage_rates,
        "score_history_lengths": score_history_lengths,
        "mean_score_history_length": mean_score_history_length,
        "score_eval_time": dtaci.score_eval_time,
        "score_eval_mean_ms": score_eval_mean_ms,
        "beta_compute_time": dtaci.beta_compute_time,
        "beta_compute_mean_ms": beta_compute_mean_ms,
        "expert_update_time": dtaci.expert_update_time,
        "expert_update_mean_ms": expert_update_mean_ms,
        "threshold_quantile_time": dtaci.threshold_quantile_time,
        "threshold_quantile_mean_ms": threshold_quantile_mean_ms,
        "params": {
            "delta": delta,
            "gamma_candidates": gamma_candidates,
            "window_size": window_size,
            **ONLINE_PROTOCOL_METADATA,
            "prediction_threshold_timing": "pre_update",
            "prediction_volume_timing": "pre_update",
            "step_timing_scope": "online_evaluation_and_update",
            "initialization_time": initialization_time,
            "reference_distribution": "shared_window",
            "implementation_version": ACI_IMPLEMENTATION_VERSION,
        },
    }


def run_aci(
    X_stream,
    residuals,
    calibration_data,
    delta=0.9,
    gamma=0.01,
    window_size=100,
    score_fn=lambda x, y: float(np.linalg.norm(y)),
    verbose=False,
    progress=False,
):
    """Run one corrected fixed-step ACI learner."""
    if len(X_stream) != len(residuals):
        raise ValueError("X_stream and residuals must have the same length")
    initialization_start = time.perf_counter()
    calibration_scores = [float(score_fn(x, z)) for x, z in calibration_data]
    learner = FixedACI(calibration_scores, delta, gamma, window_size)
    initialization_time = time.perf_counter() - initialization_start

    T = len(residuals)
    thresholds = np.zeros(T, dtype=float)
    prediction_thresholds = np.zeros(T, dtype=float)
    volumes = np.zeros(T, dtype=float)
    prediction_volumes = np.zeros(T, dtype=float)
    covered = np.zeros(T, dtype=bool)
    miscoverage_rates = np.zeros(T, dtype=float)
    post_update_miscoverage_rates = np.zeros(T, dtype=float)
    score_history_lengths = np.zeros(T, dtype=int)
    step_total_time = 0.0
    iterator = trange(T, desc=f"ACI (gamma={gamma:g})") if progress else range(T)
    for t in iterator:
        step_start = time.perf_counter()
        score = float(score_fn(X_stream[t], residuals[t]))
        threshold = learner.current_threshold
        prediction_thresholds[t] = threshold
        prediction_volumes[t] = np.pi * threshold**2
        miscoverage_rates[t] = learner.alpha_t
        covered[t] = score <= threshold
        if learner.observe(score) != covered[t]:
            raise RuntimeError("ACI prediction and update coverage events diverged")
        thresholds[t] = learner.current_threshold
        volumes[t] = np.pi * thresholds[t] ** 2
        post_update_miscoverage_rates[t] = learner.alpha_t
        score_history_lengths[t] = len(learner.score_history)
        step_total_time += time.perf_counter() - step_start

    coverage = (
        np.cumsum(covered) / np.arange(1, T + 1) if T else np.asarray([], dtype=float)
    )
    runtime = step_total_time
    step_mean_ms = step_total_time / T * 1e3 if T else 0.0
    if verbose:
        final_threshold = thresholds[-1] if T else learner.current_threshold
        final_coverage = coverage[-1] if T else np.nan
        print(
            f"ACI gamma={gamma:g}: coverage={final_coverage:.2%}, "
            f"threshold={final_threshold:.4f}"
        )
    return {
        "thresholds": thresholds,
        "prediction_thresholds": prediction_thresholds,
        "prediction_volumes": prediction_volumes,
        "coverage": coverage,
        "volumes": volumes,
        "covered": covered,
        "runtime": runtime,
        "step_mean_ms": step_mean_ms,
        "miscoverage_rates": miscoverage_rates,
        "post_update_miscoverage_rates": post_update_miscoverage_rates,
        "score_history_lengths": score_history_lengths,
        "params": {
            "method": "ACI",
            "delta": float(delta),
            "gamma": float(gamma),
            "window_size": window_size,
            **ONLINE_PROTOCOL_METADATA,
            "prediction_threshold_timing": "pre_update",
            "prediction_volume_timing": "pre_update",
            "step_timing_scope": "online_evaluation_and_update",
            "initialization_time": initialization_time,
            "reference_distribution": "shared_window",
            "implementation_version": ACI_IMPLEMENTATION_VERSION,
        },
    }


def run_aci_experts(
    X_stream,
    residuals,
    calibration_data,
    delta=0.9,
    window_size=100,
    gamma_candidates=None,
    score_fn=lambda x, y: float(np.linalg.norm(y)),
    verbose=False,
    progress=False,
):
    """Run an independent fixed-step ACI learner for every requested gamma."""
    gammas = DEFAULT_GAMMAS if gamma_candidates is None else gamma_candidates
    gamma_values = [float(gamma) for gamma in gammas]
    if len(gamma_values) != len(set(gamma_values)):
        raise ValueError("gamma_candidates must not contain duplicates")
    experts = {}
    for gamma in gamma_values:
        experts[gamma_key(gamma)] = run_aci(
            X_stream,
            residuals,
            calibration_data,
            delta=delta,
            gamma=gamma,
            window_size=window_size,
            score_fn=score_fn,
            verbose=verbose,
            progress=progress,
        )
    return {
        "gammas": gamma_values,
        "experts": experts,
        "params": {
            "method": "ACI expert sweep",
            "delta": float(delta),
            "window_size": window_size,
            "gamma_candidates": gamma_values,
            **ONLINE_PROTOCOL_METADATA,
            "prediction_threshold_timing": "pre_update",
            "prediction_volume_timing": "pre_update",
            "reference_distribution": "shared_window",
            "implementation_version": ACI_IMPLEMENTATION_VERSION,
        },
    }


def _run_online_quantile_baseline(
    method_cls,
    method_label,
    X_stream,
    residuals,
    calibration_data,
    delta,
    score_fn,
    verbose,
    progress,
    **method_kwargs,
):
    """Run a scalar online quantile method with prediction-before-update timing."""
    if len(X_stream) != len(residuals):
        raise ValueError("X_stream and residuals must have the same length")
    if verbose:
        print(f"Running {method_label}...")

    initialization_start = time.perf_counter()
    method = method_cls(
        score_fn=score_fn,
        delta=delta,
        calibration_data=calibration_data,
        **method_kwargs,
    )
    initialization_time = time.perf_counter() - initialization_start
    T = len(residuals)
    prediction_thresholds = np.zeros(T, dtype=float)
    thresholds = np.zeros(T, dtype=float)
    volumes = np.zeros(T, dtype=float)
    prediction_volumes = np.zeros(T, dtype=float)
    covered = np.zeros(T, dtype=bool)
    step_times = np.zeros(T, dtype=float)
    active_expert_counts = np.zeros(T, dtype=int) if isinstance(method, SAOCP) else None
    active_expert_start_times = [] if isinstance(method, SAOCP) else None

    iterator = trange(T, desc=method_label) if progress else range(T)
    for t in iterator:
        step_start = time.perf_counter()
        # q_t is read and stored before s_t is allowed to update the learner.
        prediction = method.prepare_prediction(X_stream[t])
        threshold = float(prediction.threshold)
        prediction_thresholds[t] = threshold
        prediction_volumes[t] = np.pi * threshold**2
        if active_expert_counts is not None:
            active_expert_counts[t] = method.active_expert_count
            active_expert_start_times.append(method.active_expert_start_times)
        prediction_covered = prediction.contains(X_stream[t], residuals[t])
        updated_covered = method.update(X_stream[t], residuals[t], prediction)
        if bool(updated_covered) != bool(prediction_covered):
            raise RuntimeError(
                f"{method_label} cached prediction coverage changed during update"
            )
        covered[t] = prediction_covered
        # Reading SAOCP here idempotently prepares round t + 1. The next
        # observation will use this exact cached aggregate prediction.
        thresholds[t] = float(method.current_threshold)
        volumes[t] = np.pi * thresholds[t] ** 2
        step_times[t] = time.perf_counter() - step_start

    coverage = (
        np.cumsum(covered) / np.arange(1, T + 1) if T else np.asarray([], dtype=float)
    )
    step_total_time = float(np.sum(step_times))
    runtime = step_total_time
    step_mean_ms = step_total_time / T * 1e3 if T else 0.0

    if verbose:
        final_threshold = thresholds[-1] if T else method.current_threshold
        final_coverage = coverage[-1] if T else np.nan
        print(f"  Final post-update threshold: {final_threshold:.4f}")
        print(f"  Overall coverage: {final_coverage:.2%}")
        print(f"  Runtime: {runtime:.2f} seconds")
        print(f"  Mean step time: {step_mean_ms:.4f} ms/call")

    result = {
        "thresholds": thresholds,
        "prediction_thresholds": prediction_thresholds,
        "prediction_volumes": prediction_volumes,
        "coverage": coverage,
        "volumes": volumes,
        "covered": covered,
        "runtime": runtime,
        "step_times": step_times,
        "step_total_time": step_total_time,
        "step_mean_ms": step_mean_ms,
        "params": {
            **method.params,
            **ONLINE_PROTOCOL_METADATA,
            "prediction_threshold_timing": "pre_update",
            "prediction_volume_timing": "pre_update",
            "step_timing_scope": "online_evaluation_and_update",
            "initialization_time": initialization_time,
            "implementation_version": ONLINE_QUANTILE_IMPLEMENTATION_VERSIONS[
                method_label
            ],
        },
    }
    if active_expert_counts is not None:
        result["active_expert_counts"] = active_expert_counts
        result["active_expert_start_times"] = active_expert_start_times
    return result


def run_sfogd(
    X_stream,
    residuals,
    calibration_data,
    delta=0.9,
    max_scale=None,
    score_fn=lambda x, y: float(np.linalg.norm(y)),
    verbose=False,
    progress=False,
):
    """Run standalone SF-OGD (Algorithm 2) on an L2 residual-score stream."""
    return _run_online_quantile_baseline(
        ScaleFreeOGD,
        "SF-OGD",
        X_stream,
        residuals,
        calibration_data,
        delta,
        score_fn,
        verbose,
        progress,
        max_scale=max_scale,
    )


def run_saocp(
    X_stream,
    residuals,
    calibration_data,
    delta=0.9,
    lifetime=8,
    max_scale=None,
    score_fn=lambda x, y: float(np.linalg.norm(y)),
    verbose=False,
    progress=False,
):
    """Run SAOCP (Algorithm 1) with finite-lifetime SF-OGD experts."""
    return _run_online_quantile_baseline(
        SAOCP,
        "SAOCP",
        X_stream,
        residuals,
        calibration_data,
        delta,
        score_fn,
        verbose,
        progress,
        lifetime=lifetime,
        max_scale=max_scale,
    )


def run_splitcp(residuals, calibration_residuals, delta=0.9, verbose=False):
    """
    Run Split Conformal Prediction on residual stream.

    Args:
        residuals: Residual stream (T, 2)
        calibration_residuals: Calibration residuals (n_cal, 2)
        delta: Target coverage
        verbose: Whether to print progress information

    Returns:
        dict with threshold, thresholds, coverage, volumes, covered, runtime, params
    """
    if verbose:
        print("Running Split-CP...")

    start_time = time.perf_counter()
    scores = np.linalg.norm(calibration_residuals, axis=1)
    conformal_q = conformalized_quantile(len(scores), delta)
    conformal_bound = conformal_threshold(scores, delta)

    if verbose:
        print(f"  Split-CP bound: {conformal_bound:.4f} (quantile={conformal_q:.3f})")

    T = len(residuals)
    covered = np.linalg.norm(residuals, axis=1) <= conformal_bound
    coverage = np.cumsum(covered) / np.arange(1, T + 1)
    thresholds = np.full(T, conformal_bound)
    volumes = np.full(T, np.pi * conformal_bound**2)
    runtime = time.perf_counter() - start_time
    step_mean_ms = runtime / T * 1000 if T > 0 else 0.0

    if verbose:
        print(f"  Overall coverage: {coverage[-1]:.2%}")
        print(f"  Runtime: {runtime:.2f} seconds")
        print(f"  Mean step time: {step_mean_ms:.4f} ms/call")

    return {
        "threshold": conformal_bound,
        "thresholds": thresholds,
        "prediction_thresholds": thresholds.copy(),
        "coverage": coverage,
        "volumes": volumes,
        "prediction_volumes": volumes.copy(),
        "covered": covered,
        "runtime": runtime,
        "step_mean_ms": step_mean_ms,
        "params": {
            "delta": delta,
            "conformal_q": conformal_q,
            **ONLINE_PROTOCOL_METADATA,
            "prediction_threshold_timing": "pre_update",
            "prediction_volume_timing": "pre_update",
            "score_update_effective": "static",
        },
    }


def run_shapecp(
    residuals,
    calibration_residuals,
    delta=0.9,
    de="mckde",
    cl="meanshift",
    st="convexhull",
    verbose=False,
):
    """
    Run Shape-Optimized Conformal Prediction on residual stream.

    Fits a ConformalRegion on the first half of calibration data and
    conformalizes on the second half, then evaluates coverage on the stream.
    The region shape is fixed (static baseline, like SplitCP).

    Args:
        residuals: Residual stream (T, d)
        calibration_residuals: Calibration residuals (n_cal, d)
        delta: Target coverage
        de: Density estimator ('kde' or 'mckde')
        cl: Clustering algorithm ('meanshift')
        st: Shape template ('hyperrectangle', 'convexhull', or 'ellipse')
        verbose: Whether to print progress information

    Returns:
        dict with threshold, thresholds, coverage, volumes, covered, runtime, params
    """
    from conformal_region_designer.split import ConformalRegion

    if verbose:
        print("Running Shape-CP...")

    start_time = time.perf_counter()

    n_cal = len(calibration_residuals)
    n_cal_one = n_cal // 2
    Z_cal_one = calibration_residuals[:n_cal_one]
    Z_cal_two = calibration_residuals[n_cal_one:]

    cregion = ConformalRegion(de=de, cl=cl, st=st, delta=delta)
    cregion.fit(Z_cal_one, verbose=verbose)

    cregion.conformalize(Z_cal_two)
    target_score = cregion.target_score

    if verbose:
        print(f"  Shape-CP target score: {target_score:.4f}")

    T = len(residuals)
    # After adjust_shapes, a point is covered iff its score <= 0
    raw_scores = cregion.calculate_scores(residuals)
    covered = raw_scores <= 0
    coverage = np.cumsum(covered) / np.arange(1, T + 1)
    region_volume = float(cregion.volume())
    thresholds = np.full(T, target_score)
    volumes = np.full(T, region_volume)
    runtime = time.perf_counter() - start_time
    step_mean_ms = runtime / T * 1000 if T > 0 else 0.0

    if verbose:
        print(f"  Overall coverage: {coverage[-1]:.2%}")
        print(f"  Region volume: {region_volume:.4f}")
        print(f"  Runtime: {runtime:.2f} seconds")
        print(f"  Mean step time: {step_mean_ms:.4f} ms/call")

    return {
        "threshold": target_score,
        "thresholds": thresholds,
        "prediction_thresholds": thresholds.copy(),
        "coverage": coverage,
        "volumes": volumes,
        "prediction_volumes": volumes.copy(),
        "covered": covered,
        "runtime": runtime,
        "step_mean_ms": step_mean_ms,
        "params": {
            "delta": delta,
            "conf_delta": conformalized_quantile(len(Z_cal_two), delta),
            "de": de,
            "cl": cl,
            "st": st,
            **ONLINE_PROTOCOL_METADATA,
            "prediction_threshold_timing": "pre_update",
            "prediction_volume_timing": "pre_update",
            "score_update_effective": "static",
        },
    }


def online_baseline_summary(method: str, result: dict) -> dict:
    """Build the required summary fields for SF-OGD or SAOCP."""
    if method not in ONLINE_BASELINE_SUMMARY_FIELDS:
        raise ValueError(f"Unknown online baseline: {method}")
    return scalar_result_summary(method, result)


def scalar_result_summary(method: str, result: dict) -> dict:
    """Build the standard scalar summary fields for one method result."""
    thresholds = np.asarray(result["thresholds"], dtype=float)
    coverage = np.asarray(result["coverage"], dtype=float)
    volumes = np.asarray(result["volumes"], dtype=float)
    finite_volumes = volumes[np.isfinite(volumes)]
    return {
        f"{method}_final_coverage": float(coverage[-1]) if coverage.size else np.nan,
        f"{method}_final_threshold": (
            float(thresholds[-1]) if thresholds.size else np.nan
        ),
        f"{method}_mean_volume": (
            float(np.mean(finite_volumes)) if finite_volumes.size else np.nan
        ),
        f"{method}_runtime": float(result["runtime"]),
        f"{method}_step_mean_ms": float(result["step_mean_ms"]),
        f"{method}_inf_thresholds": int(np.isinf(thresholds).sum()),
    }


def adaptnc_result_summary(method: str, result: dict) -> dict:
    """Build scalar summary fields for one corrected AdaptNC variant."""
    summary = scalar_result_summary(method, result)
    for key, value in result.items():
        if key == "params" or isinstance(value, (dict, list, tuple, np.ndarray)):
            continue
        if isinstance(value, (bool, int, float, np.integer, np.floating)):
            summary[f"{method}_{key}"] = (
                value.item() if hasattr(value, "item") else value
            )
    return summary


def additional_baseline_summary(uniform_result: dict, aci_result: dict) -> dict:
    """Return flat summary fields for uniform AdaptNC and every ACI gamma."""
    summary = scalar_result_summary(ADDITIONAL_BASELINE_METHOD, uniform_result)
    for gamma in DEFAULT_GAMMAS:
        key = gamma_key(gamma)
        summary.update(
            scalar_result_summary(ACI_SUMMARY_PREFIXES[key], aci_result["experts"][key])
        )
    return summary


def additional_baselines_complete(summary: dict) -> bool:
    """Whether a summary contains uniform AdaptNC and the complete ACI sweep."""
    prefixes = [ADDITIONAL_BASELINE_METHOD, *ACI_SUMMARY_PREFIXES.values()]
    required = {
        f"{prefix}_{suffix}"
        for prefix in prefixes
        for suffix in STANDARD_SUMMARY_SUFFIXES
    }
    return required.issubset(summary)


def comparison_extensions_complete(
    summary: dict,
    output_dir,
    filename_suffix: str,
    expected_length: int,
    delta: float,
    k_calibration: int,
    window_size: int,
    update_period: int,
    common_run_signature: str,
    gamma_candidates=DEFAULT_GAMMAS,
    score_memory_rho: float = DEFAULT_SCORE_MEMORY_RHO,
) -> bool:
    """Check all corrected/new baseline files and summary fields for one run."""
    output_dir = Path(output_dir)
    paths = {
        method: output_dir / f"{method}_results{filename_suffix}.json"
        for method in (
            "adaptnc",
            "adaptnc_noreplay",
            "sfogd",
            "saocp",
            "dtaci",
            "adaptnc_uniform",
            "aci_experts",
        )
    }
    if not all(path.exists() for path in paths.values()):
        return False
    if not (
        online_baselines_complete(summary) and additional_baselines_complete(summary)
    ):
        return False
    if not {f"dtaci_{suffix}" for suffix in STANDARD_SUMMARY_SUFFIXES}.issubset(
        summary
    ):
        return False
    for method in ("adaptnc", "adaptnc_noreplay"):
        if not {f"{method}_{suffix}" for suffix in STANDARD_SUMMARY_SUFFIXES}.issubset(
            summary
        ):
            return False

    def metadata_matches(result):
        metadata = result.get("run_params", result)
        return (
            int(metadata.get("T", -1)) == int(expected_length)
            and float(metadata.get("delta", np.nan)) == float(delta)
            and int(metadata.get("k_calibration", -1)) == int(k_calibration)
        )

    adaptnc = load_json_arrays(
        paths["adaptnc"],
        [
            "thresholds",
            "prediction_thresholds",
            "coverage",
            "volumes",
            "prediction_volumes",
            "covered",
            "score_weight_update_times",
            "score_weight_effective_sample_sizes",
            "score_weight_maxima",
            "score_weight_history_lengths",
        ],
    )
    adaptnc_noreplay = load_json_arrays(
        paths["adaptnc_noreplay"],
        [
            "thresholds",
            "prediction_thresholds",
            "coverage",
            "volumes",
            "prediction_volumes",
            "covered",
            "score_weight_update_times",
            "score_weight_effective_sample_sizes",
            "score_weight_maxima",
            "score_weight_history_lengths",
        ],
    )
    sfogd = load_json_arrays(
        paths["sfogd"],
        [
            "thresholds",
            "prediction_thresholds",
            "coverage",
            "volumes",
            "prediction_volumes",
            "covered",
        ],
    )
    saocp = load_json_arrays(
        paths["saocp"],
        [
            "thresholds",
            "prediction_thresholds",
            "coverage",
            "volumes",
            "prediction_volumes",
            "covered",
        ],
    )
    dtaci = load_json_arrays(
        paths["dtaci"],
        [
            "thresholds",
            "prediction_thresholds",
            "coverage",
            "volumes",
            "prediction_volumes",
            "covered",
        ],
    )
    uniform = load_json_arrays(
        paths["adaptnc_uniform"],
        [
            "thresholds",
            "prediction_thresholds",
            "coverage",
            "volumes",
            "prediction_volumes",
            "covered",
        ],
    )
    aci = _load_aci_sweep(paths["aci_experts"])
    return (
        metadata_matches(adaptnc)
        and metadata_matches(adaptnc_noreplay)
        and metadata_matches(sfogd)
        and metadata_matches(saocp)
        and metadata_matches(dtaci)
        and metadata_matches(uniform)
        and metadata_matches(aci)
        and valid_adaptnc_cache(
            adaptnc,
            expected_length,
            delta,
            window_size,
            replay=True,
            uniform_window_weights=False,
            expected_common_signature=common_run_signature,
            update_period=update_period,
            bw_factor=9.0,
            gamma_candidates=gamma_candidates,
            score_memory_rho=score_memory_rho,
        )
        and valid_adaptnc_cache(
            adaptnc_noreplay,
            expected_length,
            delta,
            window_size,
            replay=False,
            uniform_window_weights=False,
            expected_common_signature=common_run_signature,
            update_period=update_period,
            bw_factor=9.0,
            gamma_candidates=gamma_candidates,
            score_memory_rho=score_memory_rho,
        )
        and _valid_online_baseline_cache(
            sfogd, expected_length, common_run_signature, "SF-OGD", delta
        )
        and _valid_online_baseline_cache(
            saocp, expected_length, common_run_signature, "SAOCP", delta
        )
        and valid_corrected_dtaci_cache(
            dtaci,
            expected_length,
            delta,
            window_size,
            expected_common_signature=common_run_signature,
        )
        and _valid_uniform_cache(
            uniform,
            expected_length,
            delta,
            window_size,
            common_run_signature,
            update_period,
            9.0,
        )
        and _valid_aci_sweep_cache(
            aci, expected_length, delta, window_size, common_run_signature
        )
    )


def online_baselines_complete(summary: dict) -> bool:
    """Whether a cached summary contains every required new-baseline field."""
    required = set().union(*ONLINE_BASELINE_SUMMARY_FIELDS.values())
    return required.issubset(summary)


def _valid_online_baseline_cache(
    result: dict,
    expected_length: int,
    expected_common_signature: str | None = None,
    expected_method: str | None = None,
    delta: float | None = None,
) -> bool:
    required = {
        "thresholds",
        "prediction_thresholds",
        "coverage",
        "volumes",
        "covered",
        "runtime",
        "step_mean_ms",
    }
    if not required.issubset(result):
        return False

    arrays = {
        key: np.asarray(result[key])
        for key in (
            "thresholds",
            "prediction_thresholds",
            "coverage",
            "volumes",
            "covered",
        )
    }
    if any(
        array.ndim != 1 or len(array) != expected_length for array in arrays.values()
    ):
        return False
    for key in ("thresholds", "prediction_thresholds", "coverage", "volumes"):
        if not np.all(np.isfinite(arrays[key])):
            return False
    if np.any(arrays["thresholds"] < 0) or np.any(arrays["volumes"] < 0):
        return False
    params = _method_params(result)
    expected_version = ONLINE_QUANTILE_IMPLEMENTATION_VERSIONS.get(expected_method)
    if not (
        params.get("implementation_version")
        in ONLINE_QUANTILE_IMPLEMENTATION_VERSIONS.values()
        and (
            expected_version is None
            or params.get("implementation_version") == expected_version
        )
        and params.get("threshold_timing") == "post_update"
        and params.get("coverage_timing") == "pre_update_prediction"
        and _common_signature_matches(result, expected_common_signature)
        and (expected_method is None or params.get("method") == expected_method)
        and (delta is None or float(params.get("delta", np.nan)) == float(delta))
        and (expected_method != "SAOCP" or int(params.get("lifetime_base", -1)) == 8)
    ):
        return False
    return all(
        np.isfinite(float(result[key])) and float(result[key]) >= 0
        for key in ("runtime", "step_mean_ms")
    )


def _method_params(result: dict) -> dict:
    return result.get("params", result.get("method_params", {}))


def _valid_scalar_cache(
    result: dict,
    expected_length: int,
    *,
    require_prediction_thresholds: bool = False,
) -> bool:
    required = {
        "thresholds",
        "coverage",
        "volumes",
        "covered",
        "runtime",
        "step_mean_ms",
    }
    if require_prediction_thresholds:
        required.add("prediction_thresholds")
    if not required.issubset(result):
        return False
    arrays = {
        key: np.asarray(result[key])
        for key in required
        if key not in {"runtime", "step_mean_ms"}
    }
    if any(
        array.ndim != 1 or len(array) != expected_length for array in arrays.values()
    ):
        return False
    if not np.all(np.isfinite(arrays["coverage"])):
        return False
    for key in ("thresholds", "volumes"):
        if np.any(np.isnan(arrays[key])) or np.any(arrays[key] < 0):
            return False
    return all(
        np.isfinite(float(result[key])) and float(result[key]) >= 0
        for key in ("runtime", "step_mean_ms")
    )


def valid_corrected_dtaci_cache(
    result: dict,
    expected_length: int,
    delta: float,
    window_size: int,
    gamma_candidates=DEFAULT_GAMMAS,
    expected_common_signature: str | None = None,
) -> bool:
    """Validate DtACI data and reject pre-correction cached trajectories."""
    params = _method_params(result)
    return (
        _valid_scalar_cache(result, expected_length, require_prediction_thresholds=True)
        and params.get("implementation_version") == ACI_IMPLEMENTATION_VERSION
        and params.get("threshold_timing") == "post_update"
        and params.get("coverage_timing") == "pre_update_prediction"
        and params.get("prediction_threshold_timing") == "pre_update"
        and params.get("reference_distribution") == "shared_window"
        and float(params.get("delta", np.nan)) == float(delta)
        and int(params.get("window_size", -1)) == int(window_size)
        and np.array_equal(
            np.asarray(params.get("gamma_candidates", []), dtype=float),
            np.asarray(gamma_candidates, dtype=float),
        )
        and _common_signature_matches(result, expected_common_signature)
    )


def _valid_uniform_cache(
    result: dict,
    expected_length: int,
    delta: float,
    window_size: int,
    expected_common_signature: str | None = None,
    update_period: int | None = None,
    bw_factor: float | None = None,
) -> bool:
    return valid_adaptnc_cache(
        result,
        expected_length,
        delta,
        window_size,
        replay=False,
        uniform_window_weights=True,
        expected_common_signature=expected_common_signature,
        update_period=update_period,
        bw_factor=bw_factor,
    )


def valid_adaptnc_cache(
    result: dict,
    expected_length: int,
    delta: float,
    window_size: int,
    *,
    replay: bool,
    uniform_window_weights: bool,
    expected_common_signature: str | None = None,
    update_period: int | None = None,
    bw_factor: float | None = None,
    gamma_candidates=DEFAULT_GAMMAS,
    score_memory_rho: float = DEFAULT_SCORE_MEMORY_RHO,
) -> bool:
    """Reject AdaptNC trajectories produced before the common online protocol."""
    params = _method_params(result)
    prediction_thresholds = np.asarray(result.get("prediction_thresholds", []))
    prediction_volumes = np.asarray(result.get("prediction_volumes", []))
    base_valid = (
        _valid_scalar_cache(result, expected_length, require_prediction_thresholds=True)
        and prediction_thresholds.shape == (expected_length,)
        and not np.any(np.isnan(prediction_thresholds))
        and prediction_volumes.shape == (expected_length,)
        and not np.any(np.isnan(prediction_volumes))
        and not np.any(prediction_volumes < 0)
        and params.get("implementation_version") == ADAPTNC_IMPLEMENTATION_VERSION
        and params.get("online_protocol") == "predict_observe_evaluate_update"
        and params.get("score_update_effective") == "next_prediction"
        and bool(params.get("uniform_window_weights")) is bool(uniform_window_weights)
        and bool(params.get("replay")) is bool(replay)
        and float(params.get("delta", np.nan)) == float(delta)
        and int(params.get("window_size", -1)) == int(window_size)
        and _common_signature_matches(result, expected_common_signature)
        and (
            update_period is None
            or int(params.get("update_period", -1)) == int(update_period)
        )
        and (
            bw_factor is None
            or float(params.get("bw_factor", np.nan)) == float(bw_factor)
        )
    )
    if not base_valid or uniform_window_weights:
        return base_valid

    expected_gammas = np.asarray(gamma_candidates, dtype=float)
    if (
        expected_gammas.ndim != 1
        or expected_gammas.size == 0
        or not np.all(np.isfinite(expected_gammas))
        or np.any(expected_gammas <= 0.0)
    ):
        raise ValueError("expected gamma_candidates must be finite and positive")
    expected_memory_rates = compute_ratio_preserving_score_memory_rates(
        expected_gammas, score_memory_rho
    )
    diagnostic_keys = (
        "score_weight_update_times",
        "score_weight_effective_sample_sizes",
        "score_weight_maxima",
        "score_weight_history_lengths",
    )
    if not all(key in result for key in diagnostic_keys):
        return False
    diagnostics = [np.asarray(result[key]) for key in diagnostic_keys]
    diagnostic_length = len(diagnostics[0])
    if any(array.ndim != 1 or len(array) != diagnostic_length for array in diagnostics):
        return False
    effective_sample_sizes = diagnostics[1]
    history_lengths = diagnostics[3]
    if (
        int(result.get("slow_path_count", -1)) != diagnostic_length
        or np.any(history_lengths < 1)
        or not np.all(np.isfinite(effective_sample_sizes))
        or not np.all(np.isfinite(diagnostics[2]))
        or np.any(effective_sample_sizes < 1.0 - 1e-10)
        or np.any(effective_sample_sizes > history_lengths + 1e-10)
    ):
        return False
    return (
        params.get("historical_weighting")
        == "ratio_preserving_normalized_geometric_mixture"
        and params.get("history_weighting_implementation_version")
        == HISTORY_WEIGHTING_IMPLEMENTATION_VERSION
        and params.get("score_memory_rate_mapping") == "rho_times_gamma_over_gamma_max"
        and params.get("history_kernel_normalization") == "per_expert_before_mixing"
        and float(params.get("score_memory_rho", np.nan)) == float(score_memory_rho)
        and np.array_equal(
            np.asarray(params.get("gamma_candidates", []), dtype=float),
            expected_gammas,
        )
        and np.allclose(
            np.asarray(params.get("score_memory_rates", []), dtype=float),
            expected_memory_rates,
            rtol=1e-12,
            atol=0.0,
        )
    )


def ensure_adaptnc_result(
    path,
    common_payload,
    X_stream,
    residuals,
    calibration_data,
    delta,
    window_size,
    update_period,
    *,
    replay,
    bw_factor=9.0,
    uniform_window_weights=False,
    gamma_candidates=DEFAULT_GAMMAS,
    score_memory_rho=DEFAULT_SCORE_MEMORY_RHO,
    progress=False,
    verbose=False,
):
    """Load a corrected AdaptNC result or recompute only that invalid variant."""
    path = Path(path)
    cached = (
        load_json_arrays(
            path,
            [
                "thresholds",
                "prediction_thresholds",
                "coverage",
                "volumes",
                "prediction_volumes",
                "covered",
                "expert_weights",
                "score_weight_update_times",
                "score_weight_effective_sample_sizes",
                "score_weight_maxima",
                "score_weight_history_lengths",
            ],
        )
        if path.exists()
        else None
    )
    expected_signature = common_payload.get("common_run_signature")
    if cached is not None and valid_adaptnc_cache(
        cached,
        len(residuals),
        delta,
        window_size,
        replay=replay,
        uniform_window_weights=uniform_window_weights,
        expected_common_signature=expected_signature,
        update_period=update_period,
        bw_factor=bw_factor,
        gamma_candidates=gamma_candidates,
        score_memory_rho=score_memory_rho,
    ):
        print(f"  AdaptNC loaded from {path.name}.")
        # In-memory results have the same schema on fresh and cached runs.
        return {
            **{
                key: value for key, value in cached.items()
                if key not in common_payload and key != "method_params"
            },
            "params": _method_params(cached),
        }

    result = run_adaptnc(
        X_stream,
        residuals,
        calibration_data,
        delta=delta,
        replay=replay,
        gamma_candidates=gamma_candidates,
        window_size=window_size,
        update_period=update_period,
        bw_factor=bw_factor,
        uniform_window_weights=uniform_window_weights,
        score_memory_rho=score_memory_rho,
        progress=progress,
        verbose=verbose,
    )
    save_json(
        path,
        {
            **common_payload,
            "method_params": result["params"],
            **{key: value for key, value in result.items() if key != "params"},
        },
    )
    return result


def _valid_aci_sweep_cache(
    result: dict,
    expected_length: int,
    delta: float,
    window_size: int,
    expected_common_signature: str | None = None,
) -> bool:
    params = result.get("params", {})
    expected_keys = [gamma_key(gamma) for gamma in DEFAULT_GAMMAS]
    if (
        params.get("implementation_version") != ACI_IMPLEMENTATION_VERSION
        or params.get("threshold_timing") != "post_update"
        or params.get("coverage_timing") != "pre_update_prediction"
        or params.get("prediction_threshold_timing") != "pre_update"
        or params.get("reference_distribution") != "shared_window"
        or float(params.get("delta", np.nan)) != float(delta)
        or int(params.get("window_size", -1)) != int(window_size)
        or list(result.get("experts", {})) != expected_keys
        or not _common_signature_matches(result, expected_common_signature)
    ):
        return False
    for gamma in DEFAULT_GAMMAS:
        expert = result["experts"][gamma_key(gamma)]
        expert_params = _method_params(expert)
        if (
            not _valid_scalar_cache(
                expert, expected_length, require_prediction_thresholds=True
            )
            or float(expert_params.get("gamma", np.nan)) != float(gamma)
            or expert_params.get("implementation_version") != ACI_IMPLEMENTATION_VERSION
            or expert_params.get("threshold_timing") != "post_update"
            or expert_params.get("coverage_timing") != "pre_update_prediction"
        ):
            return False
    return True


def _load_aci_sweep(path: Path) -> dict:
    result = json.load(open(path, "r"))
    for expert in result.get("experts", {}).values():
        for key in (
            "thresholds",
            "prediction_thresholds",
            "coverage",
            "volumes",
            "prediction_volumes",
            "covered",
            "miscoverage_rates",
            "post_update_miscoverage_rates",
            "score_history_lengths",
        ):
            if key in expert:
                expert[key] = np.asarray(expert[key])
    return result


def load_aci_sweep(path) -> dict:
    """Load an ACI sweep JSON with every expert trace restored as arrays."""
    return _load_aci_sweep(Path(path))


def plot_aci_dtaci_comparison(dtaci: dict, aci_sweep: dict, output=None):
    """Plot DtACI against every fixed-gamma constituent without oracle selection."""
    import matplotlib.pyplot as plt

    gammas = np.asarray(aci_sweep["gammas"], dtype=float)
    experts = [aci_sweep["experts"][gamma_key(gamma)] for gamma in gammas]
    figure, axes = plt.subplots(2, 2, figsize=(13, 8))
    time_axis = np.arange(len(dtaci["coverage"]))
    axes[0, 0].plot(
        time_axis, dtaci["coverage"], color="black", linewidth=2.5, label="DtACI"
    )
    color_map = plt.get_cmap("viridis")
    for index, (gamma, expert) in enumerate(zip(gammas, experts)):
        color = color_map(index / max(1, len(gammas) - 1))
        axes[0, 0].plot(
            time_axis,
            expert["coverage"],
            color=color,
            linewidth=1,
            alpha=0.8,
            label=f"ACI γ={gamma:g}",
        )
    axes[0, 0].set(title="Cumulative coverage", xlabel="Timestep", ylabel="Coverage")
    axes[0, 0].grid(alpha=0.25)
    axes[0, 0].legend(ncol=2, fontsize=7)

    final_coverage = [float(expert["coverage"][-1]) for expert in experts]
    mean_thresholds = [
        float(
            np.mean(np.asarray(expert["thresholds"])[np.isfinite(expert["thresholds"])])
        )
        for expert in experts
    ]
    mean_volumes = [
        float(np.mean(np.asarray(expert["volumes"])[np.isfinite(expert["volumes"])]))
        for expert in experts
    ]
    target = float(aci_sweep["params"]["delta"])
    axes[0, 1].semilogx(gammas, final_coverage, marker="o")
    axes[0, 1].axhline(target, color="black", linestyle="--", label="Target")
    axes[0, 1].set(
        title="Fixed-ACI final coverage", xlabel="γ", ylabel="Final coverage"
    )
    axes[0, 1].legend()
    axes[1, 0].semilogx(gammas, mean_thresholds, marker="o", color="#d62728")
    axes[1, 0].set(
        title="Fixed-ACI mean post-update threshold",
        xlabel="γ",
        ylabel="Mean threshold",
    )
    axes[1, 1].semilogx(gammas, mean_volumes, marker="o", color="#2ca02c")
    axes[1, 1].set(
        title="Fixed-ACI mean finite volume", xlabel="γ", ylabel="Mean volume"
    )
    for axis in axes.flat[1:]:
        axis.grid(alpha=0.25)
    figure.tight_layout()
    if output is not None:
        figure.savefig(output, dpi=200, bbox_inches="tight")
    return figure


def ensure_corrected_dtaci_result(
    path,
    common_payload,
    X_stream,
    residuals,
    calibration_data,
    delta,
    window_size,
    progress=False,
    verbose=False,
):
    """Load corrected DtACI data or recompute only this invalidated method."""
    path = Path(path)
    common_signature = common_payload.get("common_run_signature")
    cached = (
        load_json_arrays(
            path,
            [
                "thresholds",
                "prediction_thresholds",
                "coverage",
                "volumes",
                "prediction_volumes",
                "covered",
                "expert_weights",
                "miscoverage_rates",
            ],
        )
        if path.exists()
        else None
    )
    if cached is not None and valid_corrected_dtaci_cache(
        cached,
        len(residuals),
        delta,
        window_size,
        expected_common_signature=common_signature,
    ):
        print(f"  DtACI loaded from {path.name}.")
        return cached
    result = run_dtaci(
        X_stream,
        residuals,
        calibration_data,
        delta=delta,
        window_size=window_size,
        progress=progress,
        verbose=verbose,
    )
    save_json(
        path,
        {
            **common_payload,
            "method_params": result["params"],
            **{key: value for key, value in result.items() if key != "params"},
        },
    )
    return result


def ensure_additional_baseline_results(
    output_dir,
    filename_suffix,
    common_payload,
    X_stream,
    residuals,
    calibration_data,
    delta,
    window_size,
    update_period,
    bw_factor=9.0,
    progress=False,
    verbose=False,
):
    """Load or run uniform-window AdaptNC and the complete fixed-ACI sweep."""
    output_dir = Path(output_dir)
    common_signature = common_payload.get("common_run_signature")
    uniform_path = output_dir / f"adaptnc_uniform_results{filename_suffix}.json"
    aci_path = output_dir / f"aci_experts_results{filename_suffix}.json"

    uniform = (
        load_json_arrays(
            uniform_path,
            ["thresholds", "coverage", "volumes", "covered", "expert_weights"],
        )
        if uniform_path.exists()
        else None
    )
    if uniform is None or not _valid_uniform_cache(
        uniform,
        len(residuals),
        delta,
        window_size,
        common_signature,
        update_period,
        bw_factor,
    ):
        uniform = run_adaptnc(
            X_stream,
            residuals,
            calibration_data,
            delta=delta,
            replay=False,
            window_size=window_size,
            update_period=update_period,
            bw_factor=bw_factor,
            uniform_window_weights=True,
            progress=progress,
            verbose=verbose,
        )
        save_json(
            uniform_path,
            {
                **common_payload,
                "method_params": uniform["params"],
                **{key: value for key, value in uniform.items() if key != "params"},
            },
        )
    else:
        print(f"  AdaptNC (Uniform Window) loaded from {uniform_path.name}.")

    aci = _load_aci_sweep(aci_path) if aci_path.exists() else None
    if aci is None or not _valid_aci_sweep_cache(
        aci, len(residuals), delta, window_size, common_signature
    ):
        aci = run_aci_experts(
            X_stream,
            residuals,
            calibration_data,
            delta=delta,
            window_size=window_size,
            progress=progress,
            verbose=verbose,
        )
        save_json(aci_path, {**common_payload, **aci})
    else:
        print(f"  ACI expert sweep loaded from {aci_path.name}.")
    return uniform, aci


def ensure_online_baseline_results(
    output_dir,
    filename_suffix,
    common_payload,
    X_stream,
    residuals,
    calibration_data,
    delta,
    progress=False,
    verbose=False,
):
    """Load valid SF-OGD/SAOCP caches or run and save only missing methods."""
    output_dir = Path(output_dir)
    common_signature = common_payload.get("common_run_signature")
    results = {}
    for method, runner in (("sfogd", run_sfogd), ("saocp", run_saocp)):
        path = output_dir / f"{method}_results{filename_suffix}.json"
        cached = None
        if path.exists():
            cached = load_json_arrays(
                path,
                [
                    "thresholds",
                    "prediction_thresholds",
                    "coverage",
                    "volumes",
                    "prediction_volumes",
                    "covered",
                    "step_times",
                    "active_expert_counts",
                ],
            )
            if not _valid_online_baseline_cache(
                cached,
                len(residuals),
                common_signature,
                "SF-OGD" if method == "sfogd" else "SAOCP",
                delta,
            ):
                cached = None
        if cached is not None:
            print(f"  {method.upper()} loaded from {path.name}.")
            results[method] = cached
            continue

        result = runner(
            X_stream,
            residuals,
            calibration_data,
            delta=delta,
            progress=progress,
            verbose=verbose,
        )
        save_json(
            path,
            {
                **common_payload,
                "method_params": result["params"],
                **{key: value for key, value in result.items() if key != "params"},
            },
        )
        results[method] = result
    return results["sfogd"], results["saocp"]


def print_seed_summary(summary):
    seed = summary["seed"]
    print(f"\n  Seed {seed} results:")
    print("    Coverage:")
    print(f"      AdaptNC:             {summary['adaptnc_final_coverage']:.3f}")
    print(
        f"      AdaptNC (no replay): {summary['adaptnc_noreplay_final_coverage']:.3f}"
    )
    print(f"      AdaptNC (uniform):   {summary['adaptnc_uniform_final_coverage']:.3f}")
    print(f"      DtACI:               {summary['dtaci_final_coverage']:.3f}")
    print(f"      SF-OGD:              {summary['sfogd_final_coverage']:.3f}")
    print(f"      SAOCP:               {summary['saocp_final_coverage']:.3f}")
    print(f"      SplitCP:             {summary['splitcp_final_coverage']:.3f}")
    print(f"      ShapeCP:             {summary['shapecp_final_coverage']:.3f}")
    for gamma, prefix in ACI_SUMMARY_PREFIXES.items():
        print(
            f"      ACI (gamma={gamma:<5}):   {summary[f'{prefix}_final_coverage']:.3f}"
        )
    print("    Mean Volume (finite timesteps):")
    print(f"      AdaptNC:             {summary['adaptnc_mean_volume']:.4f}")
    print(f"      AdaptNC (no replay): {summary['adaptnc_noreplay_mean_volume']:.4f}")
    print(f"      AdaptNC (uniform):   {summary['adaptnc_uniform_mean_volume']:.4f}")
    print(f"      DtACI:               {summary['dtaci_mean_volume']:.4f}")
    print(f"      SF-OGD:              {summary['sfogd_mean_volume']:.4f}")
    print(f"      SAOCP:               {summary['saocp_mean_volume']:.4f}")
    print(f"      SplitCP:             {summary['splitcp_volume']:.4f}")
    print(f"      ShapeCP:             {summary['shapecp_volume']:.4f}")
    for gamma, prefix in ACI_SUMMARY_PREFIXES.items():
        print(f"      ACI (gamma={gamma:<5}):   {summary[f'{prefix}_mean_volume']:.4f}")
    print("    Runtime (s):")
    print(f"      AdaptNC:             {summary['adaptnc_runtime']:.2f}")
    print(f"      AdaptNC (no replay): {summary['adaptnc_noreplay_runtime']:.2f}")
    print(f"      AdaptNC (uniform):   {summary['adaptnc_uniform_runtime']:.2f}")
    print(f"      DtACI:               {summary['dtaci_runtime']:.2f}")
    print(f"      SF-OGD:              {summary['sfogd_runtime']:.2f}")
    print(f"      SAOCP:               {summary['saocp_runtime']:.2f}")
    print(f"      SplitCP:             {summary['splitcp_runtime']:.2f}")
    print(f"      ShapeCP:             {summary['shapecp_runtime']:.2f}")
    for gamma, prefix in ACI_SUMMARY_PREFIXES.items():
        print(f"      ACI (gamma={gamma:<5}):   {summary[f'{prefix}_runtime']:.2f}")
    print("    AdaptNC path breakdown:")
    print(
        f"      Fast path: {summary['adaptnc_fast_path_time']:.3f}s total, "
        f"{summary['adaptnc_fast_path_count']} calls, "
        f"{summary['adaptnc_fast_path_mean_ms']:.3f}ms/call"
    )
    print(
        f"      Slow path: {summary['adaptnc_slow_path_time']:.3f}s total, "
        f"{summary['adaptnc_slow_path_count']} calls, "
        f"{summary['adaptnc_slow_path_mean_ms']:.3f}ms/call"
    )
    print("    AdaptNC (no replay) path breakdown:")
    print(
        f"      Fast path: {summary['adaptnc_noreplay_fast_path_time']:.3f}s total, "
        f"{summary['adaptnc_noreplay_fast_path_count']} calls, "
        f"{summary['adaptnc_noreplay_fast_path_mean_ms']:.3f}ms/call"
    )
    print(
        f"      Slow path: {summary['adaptnc_noreplay_slow_path_time']:.3f}s total, "
        f"{summary['adaptnc_noreplay_slow_path_count']} calls, "
        f"{summary['adaptnc_noreplay_slow_path_mean_ms']:.3f}ms/call"
    )


def print_aggregate_summary(seeds, all_summaries, avg, std):
    metric_groups = {
        "Final Coverage": [
            ("AdaptNC", "adaptnc_final_coverage"),
            ("AdaptNC (no replay)", "adaptnc_noreplay_final_coverage"),
            ("AdaptNC (uniform)", "adaptnc_uniform_final_coverage"),
            ("DtACI", "dtaci_final_coverage"),
            ("SF-OGD", "sfogd_final_coverage"),
            ("SAOCP", "saocp_final_coverage"),
            ("SplitCP", "splitcp_final_coverage"),
            ("ShapeCP", "shapecp_final_coverage"),
            *[
                (f"ACI (γ={gamma})", f"{prefix}_final_coverage")
                for gamma, prefix in ACI_SUMMARY_PREFIXES.items()
            ],
        ],
        "Mean Volume (finite timesteps)": [
            ("AdaptNC", "adaptnc_mean_volume"),
            ("AdaptNC (no replay)", "adaptnc_noreplay_mean_volume"),
            ("AdaptNC (uniform)", "adaptnc_uniform_mean_volume"),
            ("DtACI", "dtaci_mean_volume"),
            ("SF-OGD", "sfogd_mean_volume"),
            ("SAOCP", "saocp_mean_volume"),
            ("SplitCP", "splitcp_volume"),
            ("ShapeCP", "shapecp_volume"),
            *[
                (f"ACI (γ={gamma})", f"{prefix}_mean_volume")
                for gamma, prefix in ACI_SUMMARY_PREFIXES.items()
            ],
        ],
        "Runtime (s)": [
            ("AdaptNC", "adaptnc_runtime"),
            ("AdaptNC (no replay)", "adaptnc_noreplay_runtime"),
            ("AdaptNC (uniform)", "adaptnc_uniform_runtime"),
            ("DtACI", "dtaci_runtime"),
            ("SF-OGD", "sfogd_runtime"),
            ("SAOCP", "saocp_runtime"),
            ("SplitCP", "splitcp_runtime"),
            ("ShapeCP", "shapecp_runtime"),
            *[
                (f"ACI (γ={gamma})", f"{prefix}_runtime")
                for gamma, prefix in ACI_SUMMARY_PREFIXES.items()
            ],
        ],
        "AdaptNC fast path (ms/call)": [
            ("AdaptNC", "adaptnc_fast_path_mean_ms"),
            ("AdaptNC (no replay)", "adaptnc_noreplay_fast_path_mean_ms"),
        ],
        "AdaptNC slow path (ms/call)": [
            ("AdaptNC", "adaptnc_slow_path_mean_ms"),
            ("AdaptNC (no replay)", "adaptnc_noreplay_slow_path_mean_ms"),
        ],
    }

    print(f"\n{'=' * 80}")
    print(f"INDIVIDUAL SEED RESULTS  (seeds: {seeds})")
    print(f"{'=' * 80}")
    for summary in all_summaries:
        print_seed_summary(summary)

    print(f"\n{'=' * 80}")
    print(f"AGGREGATE RESULTS  (mean ± std over {len(seeds)} seeds)")
    print(f"{'=' * 80}")
    for group_name, metrics in metric_groups.items():
        print(f"\n  {group_name}:")
        for label, key in metrics:
            if key in avg:
                print(f"    {label:<22} {avg[key]:.4f} ± {std[key]:.4f}")


def run_multi_seed(
    run_single_seed_fn,
    output_dir,
    seeds,
    master_seed,
    T,
    delta,
    k_cal,
    max_workers=1,
    **kwargs,
):
    """Run run_single_seed_fn over multiple seeds, aggregate results, and save summary.

    run_single_seed_fn must accept keyword arguments:
        output_dir, T, delta, k_cal, seed
    plus any extra kwargs passed here.
    """
    if isinstance(max_workers, bool) or int(max_workers) != max_workers:
        raise ValueError("max_workers must be a positive integer")
    max_workers = int(max_workers)
    if max_workers < 1:
        raise ValueError("max_workers must be a positive integer")
    seeds = list(seeds)
    if not seeds:
        raise ValueError("seeds must contain at least one seed")

    seed_jobs = [
        {
            "output_dir": output_dir,
            "T": T,
            "delta": delta,
            "k_cal": k_cal,
            "seed": int(seed),
            **kwargs,
        }
        for seed in seeds
    ]
    if max_workers == 1:
        try:
            all_summaries = [
                run_single_seed_fn(**job)
                for job in tqdm(seed_jobs, desc="Seeds", unit="seed")
            ]
        except KeyboardInterrupt:
            print("\nInterrupted; the seed runner has stopped.")
            raise SystemExit(130) from None
    else:
        all_summaries = [None] * len(seed_jobs)
        worker_pool = _create_seed_worker_pool(max_workers)
        indexed_jobs = [
            (index, run_single_seed_fn, job) for index, job in enumerate(seed_jobs)
        ]
        try:
            completed_jobs = worker_pool.imap_unordered(
                _execute_seed_job,
                indexed_jobs,
            )
            for index, summary in tqdm(
                completed_jobs,
                total=len(indexed_jobs),
                desc="Seeds",
                unit="seed",
            ):
                all_summaries[index] = summary
        except KeyboardInterrupt:
            _terminate_seed_worker_pool(worker_pool)
            print("\nInterrupted; all seed workers have been terminated.")
            raise SystemExit(130) from None
        except BaseException:
            _terminate_seed_worker_pool(worker_pool)
            raise
        else:
            worker_pool.close()
            worker_pool.join()

    numeric_keys = [
        key
        for key, value in all_summaries[0].items()
        if isinstance(value, (float, np.floating)) or key.endswith("_inf_thresholds")
    ]
    avg = {k: float(np.mean([s[k] for s in all_summaries])) for k in numeric_keys}
    std = {k: float(np.std([s[k] for s in all_summaries])) for k in numeric_keys}

    aggregate = {
        "seeds": seeds,
        "master_seed": master_seed,
        "k_seeds": len(seeds),
        "delta": delta,
        "T": T,
        "k_calibration": k_cal,
        "per_seed_summaries": all_summaries,
        "mean": avg,
        "std": std,
    }
    save_json(output_dir / "aggregate_summary.json", aggregate)

    print_aggregate_summary(seeds, all_summaries, avg, std)

    print(f"\n{'=' * 80}")
    print("COMPLETED — all results saved to:", output_dir)
    print(f"{'=' * 80}\n")

    return aggregate


def _ignore_sigint_in_seed_worker() -> None:
    """Leave Ctrl-C handling to the parent process that owns the worker pool."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _create_seed_worker_pool(max_workers: int):
    """Create a spawn-based pool whose lifecycle is owned by ``run_multi_seed``."""
    return multiprocessing.get_context("spawn").Pool(
        processes=max_workers,
        initializer=_ignore_sigint_in_seed_worker,
    )


def _terminate_seed_worker_pool(worker_pool) -> None:
    """Terminate and reap every worker without allowing a second Ctrl-C race."""
    previous_sigint_handler = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        worker_pool.terminate()
        worker_pool.join()
    finally:
        signal.signal(signal.SIGINT, previous_sigint_handler)


def _execute_seed_job(indexed_job):
    """Execute one picklable seed job and retain its requested aggregate order."""
    index, run_single_seed_fn, job = indexed_job
    return index, run_single_seed_fn(**job)


def load_json_arrays(path: Path, array_keys):
    data = json.load(open(path, "r"))
    for k in array_keys:
        if k in data:
            arr = np.array(data[k])
            data[k] = float(arr) if arr.shape == () else arr
    return data
