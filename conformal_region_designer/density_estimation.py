import numpy as np
from sklearn.neighbors import KernelDensity
import time

from .core import DensityEstimator


def _validate_sample_weight(sample_weight, n_samples, name="sample_weight"):
    if sample_weight is None:
        return None
    weights = np.asarray(sample_weight, dtype=float)
    if weights.ndim != 1 or weights.shape[0] != n_samples:
        raise ValueError(
            f"{name} must be a 1D array with length {n_samples}, got shape {weights.shape}."
        )
    if not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError(f"{name} must be finite and non-negative.")
    total = float(np.sum(weights))
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError(f"{name} must have a positive sum.")
    return weights


def _effective_sample_size(weights: np.ndarray) -> float:
    total = float(np.sum(weights))
    return (total * total) / float(np.sum(weights**2))


class KDE(DensityEstimator):
    def __init__(
        self, bandwidth="scott", kernel="gaussian", grid_size=100, bw_factor=1.0
    ):
        self._bandwidth_rule = bandwidth
        self.bandwidth = bandwidth
        self.kernel = kernel
        self.kde = None
        self.grid_size = grid_size
        self.bw_factor = bw_factor

    def fit(self, X, delta, *, sample_weight=None):
        """
        Fit the density estimator to the data and save the range of the data

        Args:
            X (np.ndarray): Data to fit the density estimator to, shape (n_samples, n_features)
        """
        sample_weight = _validate_sample_weight(sample_weight, X.shape[0])
        self.delta = delta
        n_samples = X.shape[0]
        if sample_weight is not None:
            n_samples = _effective_sample_size(sample_weight)
        bandwidth = self._bandwidth_rule
        if bandwidth == "scott":
            bandwidth = self.bw_factor * n_samples ** (-1 / (X.shape[1] + 4))
        elif bandwidth == "silverman":
            bandwidth = self.bw_factor * (n_samples * (X.shape[1] + 2) / 4) ** (
                -1 / (X.shape[1] + 4)
            )
        self.bandwidth = bandwidth
        self.kde = KernelDensity(bandwidth=bandwidth, kernel=self.kernel)
        self.kde.fit(X, sample_weight=sample_weight)
        self.iqr = np.quantile(X, 0.75, axis=0) - np.quantile(X, 0.25, axis=0)
        # Add buffer to min/max, due to bandwidth of KDE
        self.min = np.min(X, axis=0) - 1.0 * self.iqr
        self.max = np.max(X, axis=0) + 1.0 * self.iqr

    def score_samples(self, X):
        return self.kde.score_samples(X)

    def generate_points(self, delta) -> np.ndarray:
        """
        Generate points from the density estimator that have sum of weight at least delta
        """
        # First generate a grid of points that covers the range of the data, with grid_size points in each dimension
        grid = np.meshgrid(
            *[
                np.linspace(self.min[i], self.max[i], self.grid_size)
                for i in range(len(self.min))
            ]
        )
        grid = np.array(grid).reshape(len(self.min), -1).T
        # Calculate the area of each grid cell
        grid_area = np.prod((self.max - self.min) / self.grid_size)
        # Calculate the density at each grid point
        grid_density = self.kde.score_samples(grid)
        # Calculate the weight of each grid point
        grid_weight = np.log(grid_area.astype(np.float64)) + grid_density.astype(
            np.float64
        )
        # Sort the grid points by weight from high to low
        sorted_indices = np.argsort(grid_weight)[::-1]
        # Reorder the grid and grid weight from increasing to decreasing density
        grid = grid[sorted_indices]
        grid_weight = grid_weight[sorted_indices]
        # Calculate the cumulative weight
        cum_weight = np.cumsum(np.exp(grid_weight))
        # We may run into an issue, where the cumulative weight is not 1.0 due to numerical issues
        # We can fix this by renormalizing the cumulative weight
        cum_weight /= cum_weight[-1]
        # Find the first grid point with weight at least delta
        idx = np.argmax(cum_weight >= delta)
        # Return the grid points with weight at least delta
        return grid[: idx + 1]


class MonteCarloHDR(DensityEstimator):
    """
    Approximate a high-density region by filtering draws from a Gaussian KDE.

    AdaptNC uses JAX's default Scott bandwidth, including its adjustment for
    sample weights. Its paper runner records bw_factor=9 without applying that
    multiplier to the fitted KDE. Preserve that behavior for reproducibility.
    """

    def __init__(
        self, bandwidth="scott", kernel="gaussian", sample_size=2_500, bw_factor=1.0
    ):
        if bandwidth != "scott" or kernel != "gaussian":
            raise ValueError("MonteCarloHDR uses a Gaussian KDE with Scott bandwidth")
        if not isinstance(sample_size, (int, np.integer)) or sample_size < 1:
            raise ValueError("sample_size must be a positive integer")
        self.bandwidth = bandwidth
        self.kernel = kernel
        self.bw_factor = bw_factor
        self.kde = None
        self.sample_size = sample_size
        self.kde_fit_time = 0.0
        self.resample_time = 0.0
        self.evaluate_time = 0.0
        self.threshold_time = 0.0
        self.filter_time = 0.0
        self.last_generated_points_count = 0
        self.last_fit_input_points = 0

    def fit(self, X: np.ndarray, delta, *, sample_weight=None):
        import jax
        from jax.scipy.stats import gaussian_kde

        sample_weight = _validate_sample_weight(sample_weight, X.shape[0])
        self.last_fit_input_points = int(X.shape[0])
        _fit0 = time.perf_counter()
        self.kde = gaussian_kde(dataset=X.T, weights=sample_weight)
        _fit1 = time.perf_counter()
        self.kde_fit_time = _fit1 - _fit0
        curr_key, _ = jax.random.split(jax.random.PRNGKey(seed=0))
        _rs0 = time.perf_counter()
        self.X_sample = self.kde.resample(curr_key, (self.sample_size,))
        _rs1 = time.perf_counter()
        self.resample_time = _rs1 - _rs0

    def generate_points(self, delta) -> np.ndarray:
        import jax.numpy as jnp

        if not 0 < delta < 1:
            raise ValueError("delta must be a target coverage between 0 and 1")
        _ev0 = time.perf_counter()
        sample_scores = self.kde.evaluate(self.X_sample)
        _ev1 = time.perf_counter()
        self.evaluate_time = _ev1 - _ev0
        _qt0 = time.perf_counter()
        threshold = jnp.quantile(sample_scores, 1 - delta)
        _qt1 = time.perf_counter()
        self.threshold_time = _qt1 - _qt0
        _flt0 = time.perf_counter()
        samples = self.X_sample.T[sample_scores >= threshold]
        _flt1 = time.perf_counter()
        self.filter_time = _flt1 - _flt0
        self.last_generated_points_count = int(samples.shape[0])
        return np.asarray(samples)


class NoOpDensityEstimator(DensityEstimator):
    def __init__(self) -> None:
        super().__init__()

    def fit(self, X, delta, *, sample_weight=None):
        self.data = X

    def generate_points(self, delta) -> np.ndarray:
        return self.data
