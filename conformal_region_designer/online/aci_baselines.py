"""Corrected fixed-step ACI and comparison-only DtACI state.

These implementations are intentionally separate from the legacy ``DtACI``
object used internally by AdaptNC.  Every prediction round uses one shared,
pre-observation reference window for its threshold, beta boundary, and error
events. Comparison runners evaluate coverage with that pre-update threshold and
report the state produced after applying the current observation.
"""

from __future__ import annotations

import time
from typing import Optional, Sequence

import numpy as np

from .base import target_error_rate, validate_coverage


ACI_GAMMAS = (
    0.002,
    0.004,
    0.008,
    0.016,
    0.032,
    0.064,
    0.128,
    0.256,
    0.512,
    1.024,
)
ACI_IMPLEMENTATION_VERSION = "aci_shared_window_post_update_beta_v2"


def gamma_key(gamma: float) -> str:
    """Return the stable JSON key used for a fixed-step ACI learner."""
    return f"{float(gamma):g}"


def gamma_slug(gamma: float) -> str:
    """Return a stable identifier suitable for flat summary field names."""
    return gamma_key(gamma).replace(".", "p").replace("-", "m")


def reference_window(
    score_history: Sequence[float], window_size: Optional[int]
) -> np.ndarray:
    """Return the finite pre-observation scores defining the current round."""
    if window_size is not None and window_size <= 0:
        raise ValueError("window_size must be positive or None")
    history = score_history if window_size is None else score_history[-window_size:]
    reference = np.asarray(history, dtype=float)
    if reference.ndim != 1:
        raise ValueError("score_history must be one-dimensional")
    if not np.all(np.isfinite(reference)):
        raise ValueError("reference scores must be finite")
    return reference


def conformal_threshold(reference_scores: np.ndarray, alpha_t: float) -> float:
    """Return the repository's higher-quantile threshold with its infinity guard.

    The legacy DtACI implementation used an infinite initial sentinel.  Keep
    its empty-history and nonpositive-miscoverage behavior without allowing
    that sentinel to consume one position in an otherwise finite window.
    """
    reference_scores = np.asarray(reference_scores, dtype=float)
    if reference_scores.ndim != 1 or not np.all(np.isfinite(reference_scores)):
        raise ValueError("reference_scores must be a finite one-dimensional array")
    if reference_scores.size == 0 or alpha_t <= 0.0:
        return float(np.inf)
    quantile_level = float(np.clip(1.0 - alpha_t, 0.0, 1.0))
    return float(np.quantile(reference_scores, quantile_level, method="higher"))


def smallest_containing_miscoverage(
    reference_scores: np.ndarray, score: float
) -> float:
    """Return ``sup {beta in [0, 1]: score <= Q_higher(1 - beta)}``.

    This is the finite-sample inverse of :func:`conformal_threshold`, including
    its ``method="higher"`` convention.  Except when ``score`` is no larger
    than the sample minimum, the supremum need not itself be attained: the
    region contains ``score`` immediately below the returned breakpoint, but
    can exclude it exactly at the breakpoint.
    """
    reference_scores = np.asarray(reference_scores, dtype=float)
    if reference_scores.ndim != 1 or not np.all(np.isfinite(reference_scores)):
        raise ValueError("reference_scores must be a finite one-dimensional array")
    if not np.isfinite(score):
        raise ValueError("score must be finite")
    if reference_scores.size == 0:
        return 1.0

    ordered = np.sort(reference_scores)
    if score > ordered[-1]:
        return 0.0
    if score <= ordered[0] or ordered.size == 1:
        return 1.0

    first_containing_index = int(np.searchsorted(ordered, score, side="left"))
    return float(1.0 - (first_containing_index - 1) / float(ordered.size - 1))


def rank_statistic(reference_scores: np.ndarray, score: float) -> float:
    """Backward-compatible name for the corrected finite-sample beta value."""
    return smallest_containing_miscoverage(reference_scores, score)


class FixedACI:
    """One fixed-step ACI learner with prediction-before-update semantics."""

    def __init__(
        self,
        calibration_scores: Sequence[float],
        delta: float,
        gamma: float,
        window_size: Optional[int],
    ) -> None:
        self.delta = validate_coverage(delta)
        if not np.isfinite(gamma) or gamma <= 0.0:
            raise ValueError("gamma must be finite and positive")
        self._target_error = target_error_rate(self.delta)
        self.gamma = float(gamma)
        self.window_size = window_size
        self.alpha_t = self._target_error
        self.score_history = [float(score) for score in calibration_scores]
        if not np.all(np.isfinite(self.score_history)):
            raise ValueError("calibration scores must be finite")

    @property
    def current_reference_scores(self) -> np.ndarray:
        return reference_window(self.score_history, self.window_size)

    @property
    def current_threshold(self) -> float:
        return conformal_threshold(self.current_reference_scores, self.alpha_t)

    def observe(self, score: float) -> bool:
        if not np.isfinite(score):
            raise ValueError("online scores must be finite")
        threshold = self.current_threshold
        covered = bool(score <= threshold)
        error = float(not covered)
        self.alpha_t += self.gamma * (self._target_error - error)
        self.score_history.append(float(score))
        return covered


class ComparisonDtACI:
    """DtACI state for standalone comparisons, isolated from AdaptNC internals."""

    def __init__(
        self,
        calibration_scores: Sequence[float],
        delta: float,
        gamma_candidates: Sequence[float] = ACI_GAMMAS,
        window_size: Optional[int] = 100,
    ) -> None:
        self.delta = validate_coverage(delta)
        gammas = np.asarray(gamma_candidates, dtype=float)
        if gammas.ndim != 1 or gammas.size == 0:
            raise ValueError(
                "gamma_candidates must be a nonempty one-dimensional array"
            )
        if not np.all(np.isfinite(gammas)) or np.any(gammas <= 0.0):
            raise ValueError("gamma_candidates must be finite and positive")
        if window_size is None:
            raise ValueError("DtACI requires a finite positive window_size")
        if window_size <= 0:
            raise ValueError("window_size must be positive")

        self._target_error = target_error_rate(self.delta)
        self.gamma_candidates = gammas
        self.window_size = int(window_size)
        self.num_experts = int(gammas.size)
        self.sigma = 1.0 / (2.0 * self.window_size)
        self.eta = np.sqrt(
            (np.log(2 * self.num_experts * self.window_size) + 1)
            / (self.window_size * self.delta**2 * self._target_error / 3)
        )
        self.w_t = np.ones(self.num_experts, dtype=float)
        self.p_t = np.full(self.num_experts, 1.0 / self.num_experts)
        self.miscoverage_rate_t = np.full(self.num_experts, self._target_error)
        self.current_miscoverage_rate_t = self._target_error
        self.score_history = [float(score) for score in calibration_scores]
        if not np.all(np.isfinite(self.score_history)):
            raise ValueError("calibration scores must be finite")

        self.score_eval_time = 0.0
        self.beta_compute_time = 0.0
        self.expert_update_time = 0.0
        self.threshold_quantile_time = 0.0
        self.score_history_length_total = 0
        self.observe_call_count = 0

    @property
    def current_reference_scores(self) -> np.ndarray:
        return reference_window(self.score_history, self.window_size)

    @property
    def current_threshold(self) -> float:
        return conformal_threshold(
            self.current_reference_scores, self.current_miscoverage_rate_t
        )

    def _pinball_loss(self, beta_t: float) -> np.ndarray:
        difference = beta_t - self.miscoverage_rate_t
        return self._target_error * difference - np.minimum(0.0, difference)

    def observe(self, score: float) -> bool:
        if not np.isfinite(score):
            raise ValueError("online scores must be finite")
        reference_scores = self.current_reference_scores

        threshold_start = time.perf_counter()
        prediction_threshold = conformal_threshold(
            reference_scores, self.current_miscoverage_rate_t
        )
        self.threshold_quantile_time += time.perf_counter() - threshold_start
        covered = bool(score <= prediction_threshold)

        beta_start = time.perf_counter()
        beta_t = smallest_containing_miscoverage(reference_scores, score)
        self.beta_compute_time += time.perf_counter() - beta_start

        update_start = time.perf_counter()
        losses = self._pinball_loss(beta_t)
        self.w_t *= np.exp(-self.eta * losses)
        total_weight = float(np.sum(self.w_t))
        self.w_t = (1.0 - self.sigma) * self.w_t + (
            total_weight * self.sigma / self.num_experts
        )

        expert_thresholds = np.asarray(
            [
                conformal_threshold(reference_scores, alpha_t)
                for alpha_t in self.miscoverage_rate_t
            ]
        )
        expert_errors = (score > expert_thresholds).astype(float)
        self.miscoverage_rate_t += self.gamma_candidates * (self._target_error - expert_errors)
        self.p_t = self.w_t / np.sum(self.w_t)
        self.current_miscoverage_rate_t = float(
            np.dot(self.p_t, self.miscoverage_rate_t)
        )
        self.expert_update_time += time.perf_counter() - update_start

        self.score_history.append(float(score))
        self.score_history_length_total += len(self.score_history)
        self.observe_call_count += 1
        return covered
