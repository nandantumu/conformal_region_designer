from __future__ import annotations

import time
from typing import Mapping, Optional, Union

import numpy as np

from .base import OnlineConformalRegion, OnlinePrediction, target_error_rate, validate_coverage


class DtACI(OnlineConformalRegion):
    """Dynamically Tuned Adaptive Conformal Inference

    Implements the DtACI algorithm from Gibbs and Candès (2024) for online conformal
    prediction with arbitrary distribution shifts. The algorithm adaptively tunes the
    step-size parameter using expert learning, allowing it to adapt to both the size
    and type of distribution shifts without prior knowledge. It does this by maintaining
    a set of "experts", each of which is a ACI algorithm with a different step-size (gamma) parameter.
    """

    def __init__(
        self,
        score_fn,
        delta: float = 0.95,
        gamma_candidates: Union[list[float], np.ndarray, None] = None,
        window_size: int = 200,
        initial_threshold: Optional[float] = None,
        calibration_data: Optional[list[tuple[np.ndarray, np.ndarray]]] = None,
        expert_learning_rate: float = 0.001,
        initial_expert_weights: Optional[Mapping[float, float]] = None,
    ) -> None:
        """Create a DtACI instance.

        Args:
            score_fn: Callable that returns a non-conformity score beta_t given (x, y).
            delta: Target coverage probability.
            gamma_candidates: Optional list/array of ACI step sizes. If None, a geometric
                grid of 10 values in [1, 1/512] is used.
            window_size: Number of recent points to retain for local coverage reporting.
            initial_threshold: Optional initial threshold. If None, a quantile from
                ``calibration_data`` is used; if that is absent, defaults to infinity.
            calibration_data: Optional list of (x, y) pairs used to set the initial
                threshold at the delta empirical quantile of calibration scores.
            expert_learning_rate: Learning rate for the exponential-weights expert
                aggregation.
            initial_expert_weights: Optional finite, nonnegative weights keyed by
                gamma value. They are normalized on a copy; when omitted, fresh
                construction retains the existing uniform initialization.
        """

        if gamma_candidates is None:
            # Geometric grid that spans fast to slow updates.
            gamma_candidates = np.power(2.0, -np.arange(10))
        self.gamma_candidates = np.asarray(gamma_candidates, dtype=float)
        if (
            self.gamma_candidates.size == 0
            or self.gamma_candidates.ndim != 1
            or np.any(self.gamma_candidates <= 0)
            or not np.all(np.isfinite(self.gamma_candidates))
        ):
            raise ValueError(
                "gamma_candidates must be a finite 1-D array of positive values"
            )
        if np.unique(self.gamma_candidates).size != self.gamma_candidates.size:
            raise ValueError("gamma_candidates must not contain duplicates")

        self.score_fn = score_fn
        self.delta = validate_coverage(delta)
        self._target_error = target_error_rate(self.delta)
        if window_size < 1:
            raise ValueError("window_size must be positive")
        self.window_size = window_size
        self.sigma = 1 / (2 * window_size)  # Weight smoothing factor

        self.num_experts = len(self.gamma_candidates)

        self.eta = np.sqrt(
            (np.log(2 * self.num_experts * self.window_size) + 1)
            / (
                self.window_size
                * self.delta**2
                * self._target_error**2
                / 3
            )
        )

        self.w_t = self._initialize_expert_weights(initial_expert_weights)

        self.coverage_history: list[bool] = []
        self.coverage_window: list[bool] = []
        self.beta_history: list[float] = []
        self.observations: list[tuple[np.ndarray, np.ndarray]] = []
        self.score_history: list[float] = []
        self.score_history.append(np.inf)
        self.current_obs = 0
        self.score_eval_time = 0.0
        self.beta_compute_time = 0.0
        self.expert_update_time = 0.0
        self.threshold_quantile_time = 0.0
        self.score_history_length_total = 0
        self.observe_call_count = 0

        self.miscoverage_rate_t = np.full(
            self.num_experts, self._target_error, dtype=float
        )
        self.current_miscoverage_rate_t = self._target_error
        self.current_threshold: float
        if initial_threshold is not None:
            self.current_threshold = float(initial_threshold)
        elif calibration_data is not None:
            calibration_scores = [
                self._compute_score(x, z) for (x, z) in calibration_data
            ]
            if len(calibration_scores) == 0:
                self.current_threshold = np.inf
            else:
                self.current_threshold = float(
                    np.quantile(
                        calibration_scores,
                        self.delta,
                        method="higher",
                    )
                )
        else:
            self.current_threshold = np.inf

    def _initialize_expert_weights(
        self, initial_expert_weights: Optional[Mapping[float, float]]
    ) -> np.ndarray:
        if initial_expert_weights is None:
            return np.ones(self.num_experts, dtype=float)
        if not isinstance(initial_expert_weights, Mapping):
            raise TypeError(
                "initial_expert_weights must map gamma values to expert weights"
            )

        expected = {float(gamma) for gamma in self.gamma_candidates}
        supplied = {float(gamma) for gamma in initial_expert_weights}
        if supplied != expected:
            missing = sorted(expected - supplied)
            extra = sorted(supplied - expected)
            raise ValueError(
                "initial_expert_weights gamma grid does not match "
                f"gamma_candidates (missing={missing}, extra={extra})"
            )
        weights = np.asarray(
            [initial_expert_weights[float(gamma)] for gamma in self.gamma_candidates],
            dtype=float,
        )
        if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
            raise ValueError("initial expert weights must be finite and nonnegative")
        total = float(np.sum(weights))
        if total <= 0.0:
            raise ValueError("initial expert weights must have positive total mass")
        return weights / total

    @property
    def normalized_expert_weights(self) -> np.ndarray:
        weights = np.asarray(self.w_t, dtype=float)
        if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
            raise RuntimeError("DtACI expert weights are invalid")
        total = float(np.sum(weights))
        if total <= 0.0:
            raise RuntimeError("DtACI expert weights have no positive mass")
        return (weights / total).copy()

    def expert_weight_mapping(self) -> dict[float, float]:
        """Return normalized weights keyed by their gamma/expert identity."""
        return {
            float(gamma): float(weight)
            for gamma, weight in zip(
                self.gamma_candidates, self.normalized_expert_weights
            )
        }

    def _compute_score(self, x: np.ndarray, z: np.ndarray) -> float:
        R_t = self.score_fn(x, z)
        if isinstance(R_t, np.ndarray):
            R_t = float(np.squeeze(R_t))
        return float(R_t)

    def _pinball_loss(self, beta_t: float, thresholds: np.ndarray) -> np.ndarray:
        """Evaluate pinball loss for the expert error-rate levels."""
        component_one = self._target_error * (beta_t - thresholds)
        component_two = np.fmin(0, beta_t - thresholds)
        assert np.all(component_one - component_two >= 0)
        return component_one - component_two

    def _update_expert_thresholds(self, beta_t: float) -> None:
        err_t = (beta_t <= self.miscoverage_rate_t).astype(float)
        updated = self.miscoverage_rate_t + self.gamma_candidates * (
            self._target_error - err_t
        )
        self.miscoverage_rate_t = updated

    def _update_weights(self, losses: np.ndarray) -> None:
        losses = np.asarray(losses, dtype=float)
        if losses.shape != (self.num_experts,) or not np.all(np.isfinite(losses)):
            raise ValueError("DtACI expert losses must be finite and match the grid")

        # The DtACI update is invariant to a common rescaling of all weights.
        # Normalize the incoming weights and shift the losses by their minimum
        # before exponentiation so a long no-replay run cannot underflow every
        # expert weight to zero.
        weights = self.normalized_expert_weights
        relative_losses = losses - np.min(losses)
        updated_weights = weights * np.exp(-self.eta * relative_losses)
        updated_total = float(np.sum(updated_weights))
        if not np.isfinite(updated_total) or updated_total <= 0.0:
            raise RuntimeError("DtACI expert update produced no finite weight mass")

        smoothed_weights = (1 - self.sigma) * updated_weights + (
            updated_total * self.sigma / self.num_experts
        )
        smoothed_total = float(np.sum(smoothed_weights))
        if not np.isfinite(smoothed_total) or smoothed_total <= 0.0:
            raise RuntimeError("DtACI expert smoothing produced invalid weight mass")
        self.w_t = smoothed_weights / smoothed_total

    def observe_score(
        self, x: np.ndarray, z: np.ndarray, score: float, prediction_threshold: float
    ) -> bool:
        """Apply one update using the score and threshold fixed before observation."""
        R_t = float(score)
        if not np.isfinite(R_t):
            raise ValueError("online scores must be finite")
        self.observations.append((x, z))
        # Compute beta_t as the empirical quantile over recent scores, as per Equation (3) in Section 2.2 of Gibbs and Candès (2024)
        _beta0 = time.perf_counter()
        recent_scores = np.array(self.score_history[-self.window_size :])
        recent_scores = recent_scores[np.isfinite(recent_scores)]
        if recent_scores.size == 0:
            beta_t = 0.0
        else:
            beta_t = np.sum(recent_scores > R_t) / recent_scores.size
        _beta1 = time.perf_counter()
        self.beta_compute_time += _beta1 - _beta0

        covered = R_t <= float(prediction_threshold)

        self.score_history.append(R_t)
        self.coverage_history.append(bool(covered))
        self.coverage_window.append(bool(covered))
        if len(self.coverage_window) > self.window_size:
            self.coverage_window.pop(0)
        self.beta_history.append(beta_t)
        self.current_obs += 1

        # Weight update uses the observed beta_t (non-conformity score)
        _upd0 = time.perf_counter()
        losses = self._pinball_loss(beta_t, self.miscoverage_rate_t)
        self._update_weights(losses)

        # Update each expert's ACI threshold
        self._update_expert_thresholds(beta_t)

        # Aggregate expert recommendations
        p_t = self.w_t / np.sum(self.w_t)
        self.p_t = p_t
        self.current_miscoverage_rate_t = float(np.dot(p_t, self.miscoverage_rate_t))
        if not np.isfinite(self.current_miscoverage_rate_t):
            raise RuntimeError("DtACI aggregate miscoverage rate is not finite")
        _upd1 = time.perf_counter()
        self.expert_update_time += _upd1 - _upd0
        threshold = np.float64(1 - self.current_miscoverage_rate_t)
        if threshold < 0:
            threshold = 0.0
        elif threshold > 1:
            threshold = 1.0
        _qt0 = time.perf_counter()
        self.current_threshold = np.quantile(
            self.score_history,
            threshold,
            method="higher",
        )
        _qt1 = time.perf_counter()
        self.threshold_quantile_time += _qt1 - _qt0
        self.score_history_length_total += len(self.score_history)
        self.observe_call_count += 1
        return covered

    def update(
        self, x: np.ndarray, z: np.ndarray, prediction: OnlinePrediction
    ) -> bool:
        _score0 = time.perf_counter()
        score = prediction.score(x, z)
        self.score_eval_time += time.perf_counter() - _score0
        return self.observe_score(x, z, score, prediction.threshold)

    def observe_next_point(self, x: np.ndarray, z: np.ndarray):
        return self.update(x, z, self.prepare_prediction(x))

    def get_current_region(self):
        return self.score_fn, self.current_threshold

    def is_observation_currently_covered(self, x: np.ndarray, z: np.ndarray):
        return self.prepare_prediction(x).contains(x, z)
