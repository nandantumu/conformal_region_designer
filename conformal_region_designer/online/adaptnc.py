from __future__ import annotations

import time
from copy import copy
from dataclasses import dataclass
from collections.abc import Mapping
from typing import Optional, Union

from .base import OnlineConformalRegion, OnlinePrediction, validate_coverage
from .dtaci import DtACI
import numpy as np

from conformal_region_designer.density_estimation import MonteCarloHDR
from conformal_region_designer.clustering import NoClustering
from conformal_region_designer.shapes import ConvexHullTemplate
from conformal_region_designer.conformity_optimizer import ConformalRegion


HISTORY_WEIGHTING_IMPLEMENTATION_VERSION = (
    "ratio_preserving_normalized_geometric_mixture_v1"
)


@dataclass(frozen=True)
class HistoryWeightResult:
    """Ratio-preserving historical weights, aligned oldest to newest."""

    history_weights: np.ndarray
    score_memory_rates: np.ndarray
    expert_probabilities: np.ndarray
    expert_kernels: np.ndarray
    effective_sample_size: float


def compute_ratio_preserving_score_memory_rates(
    expert_gammas, rho: float = 1.0
) -> np.ndarray:
    """Return the largest-safe common rescaling of positive DtACI gammas."""
    gammas = np.asarray(expert_gammas, dtype=float)
    if gammas.ndim != 1 or gammas.size == 0:
        raise ValueError("expert_gammas must be a nonempty one-dimensional array")
    if not np.all(np.isfinite(gammas)) or np.any(gammas <= 0.0):
        raise ValueError("expert_gammas must be finite and strictly positive")
    if np.unique(gammas).size != gammas.size:
        raise ValueError("expert_gammas must not contain duplicates")
    rho = float(rho)
    if not np.isfinite(rho) or not 0.0 < rho <= 1.0:
        raise ValueError("rho must be finite and satisfy 0 < rho <= 1")

    maximum_index = int(np.argmax(gammas))
    common_scale = rho / float(gammas[maximum_index])
    score_memory_rates = common_scale * gammas
    # Make the analytically exact endpoint exact in floating-point arithmetic.
    score_memory_rates[maximum_index] = rho
    if (
        not np.all(np.isfinite(score_memory_rates))
        or np.any(score_memory_rates <= 0.0)
        or np.any(score_memory_rates > rho)
    ):
        raise ValueError("derived score-memory rates must lie in (0, rho]")
    return score_memory_rates


def compute_ratio_preserving_history_weights(
    expert_gammas,
    expert_probabilities: Mapping[float, float],
    history_length: int,
    rho: float = 1.0,
) -> HistoryWeightResult:
    """Mix individually normalized geometric kernels by DtACI probability.

    The memory rates use one common scale,
    ``lambda_i = rho * gamma_i / max(gamma)``, so every pairwise gamma ratio is
    preserved. Rows of ``expert_kernels`` and ``history_weights`` are ordered
    oldest to newest; their ages are therefore ``L - 1, ..., 0``.
    """
    gammas = np.asarray(expert_gammas, dtype=float)
    score_memory_rates = compute_ratio_preserving_score_memory_rates(gammas, rho)
    if isinstance(history_length, bool) or int(history_length) != history_length:
        raise ValueError("history_length must be an integer at least one")
    history_length = int(history_length)
    if history_length < 1:
        raise ValueError("history_length must be at least one")
    if not isinstance(expert_probabilities, Mapping):
        raise TypeError("expert_probabilities must map gamma identities to mass")

    expected_gammas = {float(gamma) for gamma in gammas}
    supplied_gammas = {float(gamma) for gamma in expert_probabilities}
    if expected_gammas != supplied_gammas:
        missing = sorted(expected_gammas - supplied_gammas)
        extra = sorted(supplied_gammas - expected_gammas)
        raise ValueError(
            "expert_probabilities gamma grid does not match expert_gammas "
            f"(missing={missing}, extra={extra})"
        )
    probabilities = np.asarray(
        [expert_probabilities[float(gamma)] for gamma in gammas], dtype=float
    )
    if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0.0):
        raise ValueError("expert probabilities must be finite and nonnegative")
    probability_total = float(np.sum(probabilities))
    if probability_total <= 0.0:
        raise ValueError("expert probabilities must have positive total mass")
    probabilities = probabilities / probability_total

    ages = np.arange(history_length - 1, -1, -1, dtype=float)
    expert_kernels = np.empty((gammas.size, history_length), dtype=float)
    for expert_index, memory_rate in enumerate(score_memory_rates):
        if memory_rate == 1.0:
            kernel = np.zeros(history_length, dtype=float)
            kernel[-1] = 1.0
        else:
            log_kernel = ages * np.log1p(-memory_rate)
            log_kernel -= np.max(log_kernel)
            kernel = np.exp(log_kernel)
            kernel /= np.sum(kernel)
        expert_kernels[expert_index] = kernel

    history_weights = probabilities @ expert_kernels
    history_weights /= np.sum(history_weights)
    if (
        not np.all(np.isfinite(expert_kernels))
        or np.any(expert_kernels < 0.0)
        or not np.allclose(np.sum(expert_kernels, axis=1), 1.0)
    ):
        raise RuntimeError("per-expert historical kernels are invalid")
    if (
        not np.all(np.isfinite(history_weights))
        or np.any(history_weights < 0.0)
        or not np.isclose(np.sum(history_weights), 1.0)
    ):
        raise RuntimeError("mixed historical sample weights are invalid")

    effective_sample_size = float(1.0 / np.sum(history_weights**2))
    tolerance = 1e-10 * max(1, history_length)
    if not 1.0 - tolerance <= effective_sample_size <= history_length + tolerance:
        raise RuntimeError("historical-weight effective sample size is invalid")
    return HistoryWeightResult(
        history_weights=history_weights,
        score_memory_rates=score_memory_rates,
        expert_probabilities=probabilities,
        expert_kernels=expert_kernels,
        effective_sample_size=effective_sample_size,
    )


class AdaptNC(OnlineConformalRegion):
    """Online conformal prediction region using adaptive non-conformity scores.

    This class implements an online conformal prediction region that utilizes
    adaptive non-conformity scores to adjust to changing data distributions.
    The non-conformity score function is designed based on recent observations.
    It wraps the DtACI algorithm to provide adaptive score thresholds.
    """

    def __init__(
        self,
        delta: float = 0.9,
        gamma_candidates: Union[list[float], np.ndarray, None] = None,
        window_size: int = 200,
        initial_threshold: Optional[float] = None,
        calibration_data: Optional[list[tuple[np.ndarray, np.ndarray]]] = None,
        expert_learning_rate: float = 0.001,
        update_period: int = 10,
        bw_factor: float = 1.0,
        decay_rate: float = 0.25,
        uniform_window_weights: bool = False,
        score_memory_rho: float = 1.0,
    ) -> None:
        self.delta = validate_coverage(delta)
        self.window_size = window_size
        self.gamma_candidates = gamma_candidates
        self.initial_threshold = initial_threshold
        self.calibration_data = calibration_data
        self.expert_learning_rate = expert_learning_rate
        self.bw_factor = bw_factor
        self.update_period = max(1, int(update_period))
        self.uniform_window_weights = bool(uniform_window_weights)
        self.score_memory_rho = float(score_memory_rho)
        if not np.isfinite(self.score_memory_rho) or not (
            0.0 < self.score_memory_rho <= 1.0
        ):
            raise ValueError("score_memory_rho must be finite and in (0, 1]")
        if self.uniform_window_weights and self.window_size <= 0:
            raise ValueError("window_size must be positive with uniform window weights")
        if not (0.0 < decay_rate <= 1.0):
            raise ValueError("decay_rate must be in (0, 1].")
        self.decay_rate = float(decay_rate)
        self.observations: list[tuple[np.ndarray, np.ndarray]] = []
        self.score_history: list[float] = []
        self.coverage_history: list[bool] = []
        self._score_region: Optional[ConformalRegion] = None
        self.current_pcr: Optional[ConformalRegion] = None
        self.fast_path_time: float = 0.0
        self.slow_path_time: float = 0.0
        self.total_observe_time: float = 0.0
        self.coverage_eval_time: float = 0.0
        self.slow_refit_time: float = 0.0
        self.slow_dtaci_update_time: float = 0.0
        self.slow_shape_adjust_time: float = 0.0
        self.fast_path_count: int = 0
        self.slow_path_count: int = 0
        self.coverage_eval_count: int = 0
        self.slow_refit_input_points_total: int = 0
        self.slow_dtaci_update_points_total: int = 0
        self.slow_replay_calibration_points_total: int = 0
        self.dtaci_score_history_length_total: int = 0
        self.dtaci_score_history_length_count: int = 0
        self.region_de_fit_time: float = 0.0
        self.region_density_generate_time: float = 0.0
        self.region_cluster_fit_time: float = 0.0
        self.region_cluster_generate_time: float = 0.0
        self.region_shape_fit_time: float = 0.0
        self.region_score_normalization_time: float = 0.0
        self.region_kde_fit_time: float = 0.0
        self.region_kde_resample_time: float = 0.0
        self.region_kde_evaluate_time: float = 0.0
        self.region_kde_threshold_time: float = 0.0
        self.region_kde_filter_time: float = 0.0
        self.region_density_points_total: int = 0
        self.region_cluster_count_total: int = 0
        self.region_shape_count_total: int = 0
        self._prepared_prediction: Optional[OnlinePrediction] = None
        self.last_dtaci_weight_transfer: Optional[dict[str, np.ndarray]] = None
        self.last_history_weight_result: Optional[HistoryWeightResult] = None
        self.last_score_weight_probability_snapshot: Optional[np.ndarray] = None
        self.score_weight_update_times: list[int] = []
        self.score_weight_effective_sample_sizes: list[float] = []
        self.score_weight_maxima: list[float] = []
        self.score_weight_history_lengths: list[int] = []
        if self.calibration_data:
            self._fit_current_region(np.array([z for (_x, z) in self.calibration_data]))
        self.dtaci = DtACI(
            score_fn=self._compute_score,
            delta=self.delta,
            gamma_candidates=gamma_candidates,
            window_size=window_size,
            initial_threshold=initial_threshold,
            calibration_data=calibration_data,
            expert_learning_rate=expert_learning_rate,
        )
        if self.current_pcr is not None:
            self.current_pcr.shapes[0].set_score_margin(self.dtaci.current_threshold)
        self.score_memory_rates = compute_ratio_preserving_score_memory_rates(
            self.dtaci.gamma_candidates, self.score_memory_rho
        )

    def _calculate_sample_weights(
        self,
        num_points: int,
        expert_probabilities: Optional[Mapping[float, float]] = None,
    ) -> np.ndarray:
        if self.uniform_window_weights:
            return np.full(num_points, 1.0 / num_points)
        if expert_probabilities is None:
            if hasattr(self, "dtaci"):
                raise ValueError(
                    "scheduled expert-weighted fits require an explicit "
                    "pre-refit DtACI probability snapshot"
                )
            return np.ones(num_points) / num_points
        result = compute_ratio_preserving_history_weights(
            self.dtaci.gamma_candidates,
            expert_probabilities,
            num_points,
            rho=self.score_memory_rho,
        )
        self.last_history_weight_result = result
        return result.history_weights

    def _fit_current_region(
        self,
        z_values: np.ndarray,
        expert_probabilities: Optional[Mapping[float, float]] = None,
        record_weight_diagnostics: bool = False,
    ) -> None:
        if z_values.ndim != 2:
            raise ValueError("z_values must be a 2D array of observations.")
        min_points = max(3, z_values.shape[1] + 1)
        if z_values.shape[0] < min_points:
            if not self.calibration_data:
                raise RuntimeError(
                    "AdaptNC needs calibration_data to bootstrap small samples."
                )
            calibration_z = np.array([z for (_x, z) in self.calibration_data])
            z_values = np.concatenate([calibration_z, z_values], axis=0)
        sample_weight = self._calculate_sample_weights(
            z_values.shape[0], expert_probabilities
        )
        pcr = ConformalRegion(
            MonteCarloHDR(bw_factor=self.bw_factor),
            NoClustering(),
            ConvexHullTemplate,
            delta=self.delta,
        )
        pcr.fit(z_values, sample_weight=sample_weight)
        # Keep the fitted score immutable. The displayed hull shares its fitted
        # coefficients but owns the margin and the derived intersection cache.
        self._score_region = pcr
        self.current_pcr = copy(pcr)
        self.current_pcr.shapes = [copy(pcr.shapes[0])]
        if record_weight_diagnostics and not self.uniform_window_weights:
            if self.last_history_weight_result is None:
                raise RuntimeError("expert-weighted fit did not produce diagnostics")
            result = self.last_history_weight_result
            self.score_weight_update_times.append(len(self.observations))
            self.score_weight_effective_sample_sizes.append(
                result.effective_sample_size
            )
            self.score_weight_maxima.append(float(np.max(result.history_weights)))
            self.score_weight_history_lengths.append(int(z_values.shape[0]))

    def _accumulate_region_fit_stats(self) -> None:
        if self.current_pcr is None:
            return
        pcr = self.current_pcr
        self.slow_refit_input_points_total += int(getattr(pcr, "fit_input_points", 0))
        self.region_de_fit_time += float(getattr(pcr, "de_fit_time", 0.0))
        self.region_density_generate_time += float(
            getattr(pcr, "density_generate_time", 0.0)
        )
        self.region_cluster_fit_time += float(getattr(pcr, "cluster_fit_time", 0.0))
        self.region_cluster_generate_time += float(
            getattr(pcr, "cluster_generate_time", 0.0)
        )
        self.region_shape_fit_time += float(getattr(pcr, "shape_fit_time", 0.0))
        self.region_score_normalization_time += float(
            getattr(pcr, "score_normalization_time", 0.0)
        )
        self.region_density_points_total += int(
            getattr(pcr, "fit_density_points_count", 0)
        )
        self.region_cluster_count_total += int(getattr(pcr, "fit_cluster_count", 0))
        self.region_shape_count_total += int(getattr(pcr, "fit_shape_count", 0))
        de = getattr(pcr, "de", None)
        if de is not None:
            self.region_kde_fit_time += float(getattr(de, "kde_fit_time", 0.0))
            self.region_kde_resample_time += float(getattr(de, "resample_time", 0.0))
            self.region_kde_evaluate_time += float(getattr(de, "evaluate_time", 0.0))
            self.region_kde_threshold_time += float(getattr(de, "threshold_time", 0.0))
            self.region_kde_filter_time += float(getattr(de, "filter_time", 0.0))

    def _compute_score(self, x: np.ndarray, z: np.ndarray) -> float:
        if self._score_region is None:
            raise RuntimeError(
                "AdaptNC must be initialized with calibration_data before scoring."
            )
        scores = self._score_region.calculate_scores(np.atleast_2d(z))
        return float(np.squeeze(scores))

    def prepare_prediction(self, x: np.ndarray) -> OnlinePrediction:
        """Cache the region that must be used before observing the next target."""
        if self.current_pcr is None or self._score_region is None:
            raise RuntimeError(
                "AdaptNC must be initialized with calibration_data before predicting."
            )
        if self._prepared_prediction is None:
            prediction_region = self._score_region

            def prediction_score(
                _x: np.ndarray,
                z: np.ndarray,
                *,
                _region: ConformalRegion = prediction_region,
            ) -> float:
                scores = _region.calculate_scores(np.atleast_2d(z))
                return float(np.squeeze(scores))

            self._prepared_prediction = OnlinePrediction(
                score_fn=prediction_score,
                threshold=float(self.dtaci.current_threshold),
                volume=float(self.current_pcr.volume()),
            )
        return self._prepared_prediction

    def update(
        self,
        x: np.ndarray,
        z: np.ndarray,
        prediction: OnlinePrediction,
        replay: bool = True,
    ) -> bool:
        """Evaluate the cached prediction, then update state for the next round."""
        if prediction is not self._prepared_prediction:
            raise ValueError("prediction must be prepared by this AdaptNC round")

        _t0 = time.perf_counter()
        _cov0 = time.perf_counter()
        R_t = prediction.score(x, z)
        covered = bool(R_t <= prediction.threshold)
        _cov1 = time.perf_counter()
        self.coverage_eval_time += _cov1 - _cov0
        self.coverage_eval_count += 1
        self.coverage_history.append(bool(covered))
        self.score_history.append(R_t)
        self.observations.append((x, z))

        # Complete the ordinary round-t controller update before any score refit.
        _du0 = time.perf_counter()
        controller_covered = self.dtaci.observe_score(x, z, R_t, prediction.threshold)
        if bool(controller_covered) != bool(covered):
            raise RuntimeError("AdaptNC prediction and DtACI coverage events diverged")
        _du1 = time.perf_counter()

        # Fast path: only update DtACI thresholds, keep current region.
        if len(self.observations) % self.update_period != 0:
            _fp0 = time.perf_counter()
            self.current_pcr.shapes[0].set_score_margin(self.dtaci.current_threshold)
            _fp1 = time.perf_counter()
            self.fast_path_time += (_cov1 - _cov0) + (_du1 - _du0) + (_fp1 - _fp0)
            self.fast_path_count += 1
            self.dtaci_score_history_length_total += len(self.dtaci.score_history)
            self.dtaci_score_history_length_count += 1
            self.total_observe_time += _fp1 - _t0
            self._prepared_prediction = None
            return covered

        # Slow path: the round-t decision is final before refit/replay begins.
        _sp0 = time.perf_counter()
        old_dtaci = self.dtaci
        old_gammas = old_dtaci.gamma_candidates.copy()
        previous_weights = old_dtaci.normalized_expert_weights
        weight_mapping = {
            float(gamma): float(weight)
            for gamma, weight in zip(old_gammas, previous_weights)
        }
        self.last_score_weight_probability_snapshot = (
            None if self.uniform_window_weights else previous_weights.copy()
        )
        _rf0 = time.perf_counter()
        shape_observations = self.observations
        if self.uniform_window_weights:
            shape_observations = shape_observations[-self.window_size :]
        self._fit_current_region(
            np.array([z_val for (_x, z_val) in shape_observations]),
            expert_probabilities=None
            if self.uniform_window_weights
            else weight_mapping,
            record_weight_diagnostics=True,
        )
        _rf1 = time.perf_counter()
        self.slow_refit_time += _rf1 - _rf0
        self._accumulate_region_fit_stats()
        _replacement0 = time.perf_counter()
        if replay and not self.uniform_window_weights:
            calibration_cutoff = max(0, len(self.observations) - self.window_size - 1)
            calibration_data = []
            if self.calibration_data:
                calibration_data.extend(self.calibration_data)
            if calibration_cutoff > 0:
                calibration_data.extend(self.observations[:calibration_cutoff])
            recent_observations = (
                self.observations[-self.window_size :] if self.window_size > 0 else []
            )
            self.slow_dtaci_update_points_total += 1 + len(recent_observations)
            self.slow_replay_calibration_points_total += len(calibration_data)
            self.dtaci: DtACI = DtACI(
                score_fn=self._compute_score,
                delta=self.delta,
                gamma_candidates=old_gammas,
                window_size=self.window_size,
                initial_threshold=self.initial_threshold,
                calibration_data=calibration_data,
                expert_learning_rate=self.expert_learning_rate,
                initial_expert_weights=weight_mapping,
            )
            initialized_weights = self.dtaci.normalized_expert_weights
            self.last_dtaci_weight_transfer = {
                "gamma_candidates": old_gammas.copy(),
                "before_replacement": previous_weights.copy(),
                "after_initialization": initialized_weights.copy(),
            }
            for x_i, z_i in recent_observations:
                self.dtaci.observe_next_point(x_i, z_i)
            self.last_dtaci_weight_transfer["after_replay"] = (
                self.dtaci.normalized_expert_weights
            )
        else:
            self.slow_dtaci_update_points_total += 1
            self.last_dtaci_weight_transfer = None
            # The old controller already consumed round t exactly once above.
            # Only its score function changes, effective for prediction t + 1.
            self.dtaci.score_fn = self._compute_score
        _replacement1 = time.perf_counter()
        self.slow_dtaci_update_time += (_du1 - _du0) + (_replacement1 - _replacement0)

        _sa0 = time.perf_counter()
        self.current_pcr.shapes[0].set_score_margin(self.dtaci.current_threshold)
        _sa1 = time.perf_counter()
        self.slow_shape_adjust_time += _sa1 - _sa0
        _sp1 = time.perf_counter()
        self.slow_path_time += (_cov1 - _cov0) + (_sp1 - _sp0)
        self.slow_path_count += 1
        self.dtaci_score_history_length_total += len(self.dtaci.score_history)
        self.dtaci_score_history_length_count += 1
        self.total_observe_time += _sp1 - _t0
        self._prepared_prediction = None
        return covered

    def observe_next_point(self, x: np.ndarray, z: np.ndarray, replay=True):
        prediction = self.prepare_prediction(x)
        return self.update(x, z, prediction, replay=replay)

    def get_current_region(self):
        prediction = self.prepare_prediction(np.asarray([]))
        return prediction.score_fn, prediction.threshold

    def is_observation_currently_covered(self, x: np.ndarray, z: np.ndarray):
        return self.prepare_prediction(x).contains(x, z)

    def plot(self, *args, **kwargs):
        self.current_pcr.plot(*args, **kwargs)
