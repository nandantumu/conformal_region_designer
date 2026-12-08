"""Split conformal regions with a fixed, held-out calibration set."""

from .conformity_optimizer import ConformalRegion, ConformalRegionTimeSeries

__all__ = ["ConformalRegion", "ConformalRegionTimeSeries"]
