import numpy as np


def sliding_window_coverage(covered: np.ndarray, window: int = 100) -> np.ndarray:
    """Centered sliding-window coverage (mean of boolean coverage over a window).

    Args:
        covered: 1-D boolean/0-1 array of coverage indicators.
        window: positive integer window length. For even windows, the center is
            floor(window/2) so the output aligns with np.convolve(mode="same").

    Returns:
        1-D float array of the same length as ``covered`` with local coverage rates.
    """

    if window < 1:
        raise ValueError("window must be >= 1")
    covered = np.asarray(covered, dtype=float)
    if covered.size == 0:
        return covered.copy()
    kernel = np.ones(window, dtype=float) / window
    start = (window - 1) // 2
    return np.convolve(covered, kernel, mode="full")[start : start + len(covered)]
