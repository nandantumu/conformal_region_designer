"""Predictions and update protocol for online conformal methods."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from decimal import Decimal
from typing import Callable, Optional

import numpy as np


def validate_coverage(delta: float) -> float:
    delta = float(delta)
    if not 0.0 < delta < 1.0:
        raise ValueError("delta must be strictly between zero and one")
    return delta


def target_error_rate(delta: float) -> float:
    # Preserve decimal experiment targets at rank ties (0.90 maps to exactly
    # the float 0.10, which differs from the float produced by 1.0 - 0.90).
    return float(1 - Decimal(str(delta)))


@dataclass(frozen=True)
class OnlinePrediction:
    """Immutable scalar-region prediction prepared before observing the target."""

    score_fn: Callable[[np.ndarray, np.ndarray], float]
    threshold: float
    volume: Optional[float] = None

    def score(self, x: np.ndarray, z: np.ndarray) -> float:
        value = float(np.asarray(self.score_fn(x, z)).squeeze())
        if not np.isfinite(value):
            raise ValueError("online scores must be finite")
        return value

    def contains(self, x: np.ndarray, z: np.ndarray) -> bool:
        return bool(self.score(x, z) <= self.threshold)


class OnlineConformalRegion(ABC):
    """Prepare a prediction before observing each target and updating the learner."""

    @abstractmethod
    def observe_next_point(self, x: np.ndarray, z: np.ndarray) -> bool:
        """Observe the target and return the pre-update coverage decision."""

    @abstractmethod
    def get_current_region(self) -> tuple[Callable, float]:
        """Return the current score function and threshold."""

    @abstractmethod
    def is_observation_currently_covered(self, x: np.ndarray, z: np.ndarray) -> bool:
        """Evaluate coverage against the current region."""

    def get_coverage_rate(self):
        """Get the coverage rate of the conformal prediction region"""
        return np.mean(self.coverage_history)

    def prepare_prediction(self, x: np.ndarray) -> OnlinePrediction:
        """Return the current region without observing or updating on its target."""
        score_fn, threshold = self.get_current_region()
        return OnlinePrediction(score_fn=score_fn, threshold=float(threshold))
