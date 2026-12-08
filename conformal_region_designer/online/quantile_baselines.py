#
# Copyright (c) 2023 salesforce.com, inc.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# For full license text, see https://opensource.org/licenses/Apache-2.0
#
"""Native scalar-score SF-OGD and SAOCP online conformal baselines.

The algorithms are adapted from Algorithms 1 and 2 of Bhatnagar et al.,
"Improved Online Conformal Prediction via Strongly Adaptive Online Learning"
(https://arxiv.org/abs/2302.07869), and from Salesforce's Apache-2.0
``online_conformal`` implementation at revision
``95790a9b9e4061166e6d7a8a13282e019b1a8663``:

* ``online_conformal/ogd.py``
* ``online_conformal/saocp.py``
* ``online_conformal/utils.py``

This adaptation removes the Pandas, Merlion, forecasting-horizon, and symmetric
interval wrappers. It operates directly on one nonnegative NumPy scalar score
per observation and exposes this repository's ``OnlineConformalRegion``
interface. Calibration scores are replayed once through the actual online
updates. A tiny positive fallback scale is used only when calibration cannot
provide a finite positive scale; normal nonempty calibration matches upstream.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from .base import (
    validate_coverage,
    OnlineConformalRegion,
    OnlinePrediction,
)

DEFAULT_SCALE_FALLBACK = 1e-8
UPSTREAM_REVISION = "95790a9b9e4061166e6d7a8a13282e019b1a8663"


def pinball_loss(y: float, yhat: float, tau: float) -> float:
    """Return the pinball loss at target quantile ``tau``."""
    return float(max(tau * (y - yhat), (1.0 - tau) * (yhat - y)))


def pinball_loss_gradient(y: float, yhat: float, tau: float) -> float:
    """Return the pinball-loss gradient with respect to ``yhat``.

    Upstream selects the zero subgradient when ``y == yhat``.
    """
    if y > yhat:
        return -float(tau)
    if y < yhat:
        return float(1.0 - tau)
    return 0.0


def scale_free_quantile_step(
    threshold: float,
    squared_gradient_norm: float,
    score: float,
    tau: float,
    scale: float,
) -> tuple[float, float]:
    """Apply one Algorithm 2 update and return ``(threshold, grad_norm_sq)``."""
    gradient = pinball_loss_gradient(score, threshold, tau)
    squared_gradient_norm = float(squared_gradient_norm + gradient**2)
    if squared_gradient_norm > 0.0:
        threshold = max(
            0.0,
            threshold - scale / np.sqrt(3.0 * squared_gradient_norm) * gradient,
        )
    return float(threshold), squared_gradient_norm


def _resolve_scale(
    calibration_scores: np.ndarray,
    max_scale: Optional[float],
    fallback: float,
) -> float:
    if not np.isfinite(fallback) or fallback <= 0:
        raise ValueError("scale_fallback must be finite and positive")

    if max_scale is not None:
        candidate = float(max_scale)
    elif calibration_scores.size:
        candidate = float(np.sqrt(3.0) * np.max(np.abs(calibration_scores)))
    else:
        candidate = np.nan

    return candidate if np.isfinite(candidate) and candidate > 0 else float(fallback)


@dataclass
class _ScaleFreeQuantileState:
    """Shared Algorithm 2 threshold state used by both public methods."""

    threshold: float
    scale: float
    tau: float
    squared_gradient_norm: float = 0.0

    def update(self, score: float) -> None:
        self.threshold, self.squared_gradient_norm = scale_free_quantile_step(
            self.threshold,
            self.squared_gradient_norm,
            score,
            self.tau,
            self.scale,
        )


class ScaleFreeOGD(OnlineConformalRegion):
    """Standalone scale-free OGD (Algorithm 2) over the complete stream."""

    def __init__(
        self,
        score_fn: Callable[[np.ndarray, np.ndarray], float],
        delta: float = 0.9,
        calibration_data: Optional[list[tuple[np.ndarray, np.ndarray]]] = None,
        max_scale: Optional[float] = None,
        scale_fallback: float = DEFAULT_SCALE_FALLBACK,
    ) -> None:
        self.delta = validate_coverage(delta)
        self.score_fn = score_fn
        self.target_quantile = self.delta
        calibration_data = [] if calibration_data is None else calibration_data
        calibration_scores = np.asarray(
            [self._compute_score(x, z) for x, z in calibration_data],
            dtype=float,
        )
        scale = _resolve_scale(calibration_scores, max_scale, scale_fallback)
        self._state = _ScaleFreeQuantileState(0.0, scale, self.target_quantile)
        self.coverage_history: list[bool] = []
        self.current_obs = 0
        self.params = {
            "method": "SF-OGD",
            "delta": self.delta,
            "target_quantile": self.target_quantile,
            "scale": scale,
            "calibration_warm_start_size": int(calibration_scores.size),
            "score_type": "scalar_l2",
            "upstream_revision": UPSTREAM_REVISION,
        }
        for score in calibration_scores:
            self._state.update(float(score))

    @property
    def current_threshold(self) -> float:
        return self._state.threshold

    @property
    def squared_gradient_norm(self) -> float:
        return self._state.squared_gradient_norm

    def _compute_score(self, x: np.ndarray, z: np.ndarray) -> float:
        score = float(np.asarray(self.score_fn(x, z)).squeeze())
        if not np.isfinite(score):
            raise ValueError("nonconformity scores must be finite")
        return score

    def prepare_prediction(self, x: np.ndarray) -> OnlinePrediction:
        return OnlinePrediction(self.score_fn, self.current_threshold)

    def update(
        self, x: np.ndarray, z: np.ndarray, prediction: OnlinePrediction
    ) -> bool:
        score = prediction.score(x, z)
        covered = bool(score <= prediction.threshold)
        self.coverage_history.append(covered)
        self.current_obs += 1
        self._state.update(score)
        return covered

    def observe_next_point(self, x: np.ndarray, z: np.ndarray) -> bool:
        prediction = self.prepare_prediction(x)
        return self.update(x, z, prediction)

    def get_current_region(self) -> tuple[Callable, float]:
        prediction = self.prepare_prediction(np.asarray([]))
        return prediction.score_fn, prediction.threshold

    def is_observation_currently_covered(self, x: np.ndarray, z: np.ndarray) -> bool:
        return self.prepare_prediction(x).contains(x, z)


@dataclass
class _SAOCPExpert:
    """Finite-lifetime SF-OGD expert plus Algorithm 1 coin-betting state."""

    start_time: int
    state: _ScaleFreeQuantileState
    lifetime: int
    age: int = 0
    z: float = 0.0
    wz: float = 0.0

    @classmethod
    def create(
        cls,
        start_time: int,
        threshold: float,
        scale: float,
        tau: float,
        lifetime_base: int,
    ) -> "_SAOCPExpert":
        return cls(
            start_time=start_time,
            state=_ScaleFreeQuantileState(threshold, scale, tau),
            lifetime=expert_lifetime(start_time, lifetime_base),
        )

    @property
    def threshold(self) -> float:
        return self.state.threshold

    @property
    def squared_gradient_norm(self) -> float:
        return self.state.squared_gradient_norm

    @property
    def expired(self) -> bool:
        # This strict boundary intentionally matches upstream _OGD.expired.
        return self.age > self.lifetime

    @property
    def weight(self) -> float:
        return 0.0 if self.age == 0 else self.z / self.age * (1.0 + self.wz)

    def loss(self, score: float) -> float:
        return pinball_loss(score, self.threshold, self.state.tau)

    def update(self, score: float, meta_loss: float, delta: float) -> None:
        weight = self.weight
        normalized_difference = (
            (meta_loss - self.loss(score)) / self.state.scale / max(delta, 1.0 - delta)
        )
        gain = float(np.clip(normalized_difference, -float(weight > 0.0), 1.0))
        self.z += gain
        self.wz += gain * weight
        self.age += 1
        self.state.update(score)


def expert_lifetime(start_time: int, lifetime_base: int = 8) -> int:
    """Return the upstream geometric-interval lifetime for a positive time."""
    if not isinstance(start_time, (int, np.integer)) or start_time <= 0:
        raise ValueError("start_time must be a positive integer")
    if not isinstance(lifetime_base, (int, np.integer)) or lifetime_base <= 0:
        raise ValueError("lifetime_base must be a positive integer")
    power_of_two = int(start_time)
    exponent = 0
    while power_of_two % 2 == 0:
        power_of_two //= 2
        exponent += 1
    return int(lifetime_base * 2**exponent)


class SAOCP(OnlineConformalRegion):
    """Strongly Adaptive Online Conformal Prediction (Algorithm 1)."""

    def __init__(
        self,
        score_fn: Callable[[np.ndarray, np.ndarray], float],
        delta: float = 0.9,
        calibration_data: Optional[list[tuple[np.ndarray, np.ndarray]]] = None,
        lifetime: int = 8,
        max_scale: Optional[float] = None,
        scale_fallback: float = DEFAULT_SCALE_FALLBACK,
    ) -> None:
        self.delta = validate_coverage(delta)
        if not isinstance(lifetime, (int, np.integer)) or lifetime <= 0:
            raise ValueError("lifetime must be a positive integer")
        self.score_fn = score_fn
        self.target_quantile = self.delta
        self.lifetime_base = int(lifetime)
        calibration_data = [] if calibration_data is None else calibration_data
        calibration_scores = np.asarray(
            [self._compute_score(x, z) for x, z in calibration_data],
            dtype=float,
        )
        self.scale = _resolve_scale(calibration_scores, max_scale, scale_fallback)
        self.time = 1
        self.experts: dict[int, _SAOCPExpert] = {}
        self.coverage_history: list[bool] = []
        self.current_obs = 0
        self._prepared_threshold: Optional[float] = None
        self._prepared_prediction: Optional[OnlinePrediction] = None
        self.params = {
            "method": "SAOCP",
            "delta": self.delta,
            "target_quantile": self.target_quantile,
            "scale": self.scale,
            "calibration_warm_start_size": int(calibration_scores.size),
            "score_type": "scalar_l2",
            "lifetime_base": self.lifetime_base,
            "upstream_revision": UPSTREAM_REVISION,
        }
        for score in calibration_scores:
            self._update_score(float(score))

    @property
    def current_threshold(self) -> float:
        return self._prepare_round()

    @property
    def active_expert_count(self) -> int:
        return len(self.experts)

    @property
    def active_expert_start_times(self) -> list[int]:
        return list(self.experts)

    def _compute_score(self, x: np.ndarray, z: np.ndarray) -> float:
        score = float(np.asarray(self.score_fn(x, z)).squeeze())
        if not np.isfinite(score):
            raise ValueError("nonconformity scores must be finite")
        return score

    def _prior(self) -> dict[int, float]:
        if not self.experts:
            return {}
        unnormalized = {
            start: 1.0 / (start**2 * (1.0 + np.floor(np.log2(start))))
            for start in self.experts
        }
        total = float(sum(unnormalized.values()))
        return {start: value / total for start, value in unnormalized.items()}

    def aggregate_weights(self) -> dict[int, float]:
        prior = self._prior()
        masses = {
            start: prior[start] * max(0.0, expert.weight)
            for start, expert in self.experts.items()
        }
        total_mass = float(sum(masses.values()))
        if total_mass > 0.0:
            return {start: mass / total_mass for start, mass in masses.items()}
        return prior

    def _aggregate_threshold(self) -> float:
        weights = self.aggregate_weights()
        return float(
            sum(
                weights[start] * expert.threshold
                for start, expert in self.experts.items()
            )
        )

    def _prepare_round(self) -> float:
        """Prepare and cache Algorithm 1's prediction for the current round."""
        if self._prepared_threshold is not None:
            return self._prepared_threshold

        expired_starts = [
            start for start, expert in self.experts.items() if expert.expired
        ]
        for start in expired_starts:
            self.experts.pop(start)

        expert_initial_threshold = self._aggregate_threshold()
        self.experts[self.time] = _SAOCPExpert.create(
            start_time=self.time,
            threshold=expert_initial_threshold,
            scale=self.scale,
            tau=self.target_quantile,
            lifetime_base=self.lifetime_base,
        )
        self._prepared_threshold = self._aggregate_threshold()
        return self._prepared_threshold

    def _update_score(self, score: float) -> None:
        aggregate_prediction = self._prepare_round()
        meta_loss = pinball_loss(score, aggregate_prediction, self.target_quantile)
        for expert in self.experts.values():
            expert.update(score, meta_loss, self.delta)

        self.time += 1
        self._prepared_threshold = None
        self._prepared_prediction = None

    def prepare_prediction(self, x: np.ndarray) -> OnlinePrediction:
        if self._prepared_prediction is None:
            self._prepared_prediction = OnlinePrediction(
                self.score_fn, self._prepare_round()
            )
        return self._prepared_prediction

    def update(
        self, x: np.ndarray, z: np.ndarray, prediction: OnlinePrediction
    ) -> bool:
        if prediction is not self._prepared_prediction:
            raise ValueError("prediction must be prepared by this SAOCP round")
        score = prediction.score(x, z)
        covered = bool(score <= prediction.threshold)
        self.coverage_history.append(covered)
        self.current_obs += 1
        self._update_score(score)
        return covered

    def observe_next_point(self, x: np.ndarray, z: np.ndarray) -> bool:
        prediction = self.prepare_prediction(x)
        return self.update(x, z, prediction)

    def get_current_region(self) -> tuple[Callable, float]:
        prediction = self.prepare_prediction(np.asarray([]))
        return prediction.score_fn, prediction.threshold

    def is_observation_currently_covered(self, x: np.ndarray, z: np.ndarray) -> bool:
        return self.prepare_prediction(x).contains(x, z)
