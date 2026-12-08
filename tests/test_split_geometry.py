import numpy as np
import pytest

import conformal_region_designer as crd
from conformal_region_designer import split
from conformal_region_designer.clustering import NoClustering
from conformal_region_designer.density_estimation import KDE, MonteCarloHDR
from conformal_region_designer.shapes import ConvexHullTemplate
from conformal_region_designer.utils.conformal import conformal_threshold


class LegacyEstimator:
    def fit(self, X, delta):
        self.X = X
        self.delta = delta

    def generate_points(self, delta):
        assert delta == self.delta
        return self.X


def test_designer_calls_and_calibrated_hull_scores():
    assert crd.ConformalRegion is split.ConformalRegion
    assert crd.ConformalRegionTimeSeries is split.ConformalRegionTimeSeries
    legacy = crd.ConformalRegion("kde", "meanshift", "ellipse", 0.90)
    assert isinstance(legacy.de, KDE)
    assert legacy.delta == 0.90
    fit_points = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    calibration = np.array([[2, 0], [3, 0], [4, 0]])
    region = crd.ConformalRegion(LegacyEstimator(), NoClustering(), "convexhull", 0.5)
    region.fit(fit_points, False)
    scores = region.calculate_scores(calibration)
    region.conformalize(calibration)
    np.testing.assert_allclose(region.calculate_scores(calibration), scores - scores[1])
    assert region.volume() > 1
    region.conformalize(calibration)
    np.testing.assert_allclose(region.calculate_scores(calibration), scores - scores[1])


@pytest.mark.parametrize("template", ["convexhull", "hyperrectangle"])
def test_recalibrate_after_vacuous_region(template):
    rng = np.random.default_rng(11)
    fit = rng.normal(size=(5, 2))
    cal = rng.normal(size=(20, 2))
    region = crd.ConformalRegion(LegacyEstimator(), NoClustering(), template, 0.9)
    region.fit(fit)
    base_scores = region.calculate_scores(cal)
    region.conformalize(cal[:1])
    assert region.volume() == np.inf
    region.conformalize(cal)
    assert np.isfinite(region.volume())
    expected = base_scores - conformal_threshold(base_scores, 0.9)
    np.testing.assert_allclose(region.calculate_scores(cal), expected, atol=1e-8)


def test_split_quantile():
    assert conformal_threshold([5, 1, 2, 2], 0.6) == 2
    assert conformal_threshold([1, 2], 0.95) == np.inf


def test_timestep_normalization_uses_each_score_column():
    rng = np.random.default_rng(5)
    fit_points = rng.normal(size=(5, 3, 2)) * np.array([1, 2, 12])[None, :, None]
    cal = rng.normal(size=(7, 3, 2)) * 5
    region = crd.ConformalRegionTimeSeries(
        3, LegacyEstimator(), NoClustering(), "convexhull", 0.75
    )
    region.fit(fit_points, False)
    scores = np.column_stack(
        [r.calculate_scores(fit_points[:, i]) for i, r in enumerate(region.cregions)]
    )
    constants = 1 / (1e-8 + np.quantile(scores, 0.75, axis=0) - scores.min(axis=0))
    np.testing.assert_allclose(region.time_normalizing_constant, constants)
    scores = np.column_stack(
        [r.calculate_scores(cal[:, i]) for i, r in enumerate(region.cregions)]
    )
    expected_scores = (scores * constants).max(axis=1)
    region.conformalize(cal)
    np.testing.assert_allclose(
        region.calculate_scores(cal),
        expected_scores - conformal_threshold(expected_scores, 0.75),
        atol=1e-8,
    )


def test_hull_extreme_margins():
    hull = ConvexHullTemplate()
    hull.fit_shape(np.array([[0, 0], [1, 0], [0, 1]]))
    hull.set_score_margin(-100)
    assert hull.volume() == 0
    hull.set_score_margin(np.inf)
    assert hull.volume() == np.inf
    assert hull.score_points(np.array([[3, 1]]))[0] == -np.inf


def test_grid_kde_uses_effective_sample_size():
    X = np.arange(12.0)[:, None]
    weights = np.linspace(1, 2, 12)
    kde = KDE()
    kde.fit(X, 0.9, sample_weight=weights)
    n_eff = weights.sum() ** 2 / np.dot(weights, weights)
    assert kde.bandwidth == pytest.approx(n_eff ** -0.2)
    assert kde.kde.bandwidth == kde.bandwidth
    kde.fit(X, 0.9)
    assert kde.bandwidth == pytest.approx(len(X) ** -0.2)


def test_shared_monte_carlo_hdr():
    jax = pytest.importorskip("jax")
    from jax.scipy.stats import gaussian_kde

    X = np.random.default_rng(22).normal(size=(30, 2))
    assert isinstance(crd.ConformalRegion(de="mckde").de, MonteCarloHDR)
    uniform = np.full(len(X), 1 / len(X))
    samples = []
    for weights in [None, uniform, np.linspace(1, 9, len(X))]:
        reference = gaussian_kde(X.T, weights=weights)
        key, _ = jax.random.split(jax.random.PRNGKey(0))
        draws = reference.resample(key, (100,))
        density = np.asarray(reference.evaluate(draws))
        expected = np.asarray(draws.T)[density >= np.quantile(density, 0.1)]
        sampler = MonteCarloHDR(sample_size=100, bw_factor=9)
        region = crd.ConformalRegion(sampler, NoClustering(), "convexhull", 0.90)
        region.fit(X, sample_weight=weights)
        assert region.density_points.shape == (90, 2)
        np.testing.assert_allclose(region.density_points, expected, atol=1e-5)
        samples.append(region.density_points)
    np.testing.assert_allclose(samples[0], samples[1], atol=1e-5)


@pytest.mark.parametrize("weights", [[-1, 2], [0, 0], [np.nan, 1], [np.inf, 1], [1]])
def test_invalid_weights(weights):
    with pytest.raises(ValueError, match="sample_weight"):
        KDE().fit(np.array([[1.0], [2.0]]), 0.9, sample_weight=weights)
