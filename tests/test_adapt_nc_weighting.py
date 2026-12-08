import numpy as np

import conformal_region_designer.online.adaptnc as online_adapt_nc


class DummyMonteCarloHDR:
    def __init__(self, *args, **kwargs):
        self.last_sample_weight = None
        self.data = None

    def fit(self, X, delta, *, sample_weight=None):
        self.last_sample_weight = sample_weight
        self.data = X

    def generate_points(self, delta):
        return self.data


def test_uniform_window_disabled_preserves_default_weighting(monkeypatch):
    monkeypatch.setattr(online_adapt_nc, "MonteCarloHDR", DummyMonteCarloHDR)

    rng = np.random.default_rng(0)
    calibration_data = [(rng.normal(size=3), rng.normal(size=2)) for _ in range(4)]

    default = online_adapt_nc.AdaptNC(
        delta=0.9,
        calibration_data=calibration_data,
        decay_rate=0.4,
    )
    explicit_false = online_adapt_nc.AdaptNC(
        delta=0.9,
        calibration_data=calibration_data,
        decay_rate=0.4,
        uniform_window_weights=False,
    )

    np.testing.assert_array_equal(
        default.current_pcr.de.last_sample_weight,
        explicit_false.current_pcr.de.last_sample_weight,
    )


def test_adapt_nc_uniform_window_weights(monkeypatch):
    monkeypatch.setattr(online_adapt_nc, "MonteCarloHDR", DummyMonteCarloHDR)

    rng = np.random.default_rng(1)
    calibration_data = [(rng.normal(size=3), rng.normal(size=2)) for _ in range(4)]
    adapt_nc = online_adapt_nc.AdaptNC(
        delta=0.9,
        calibration_data=calibration_data,
        window_size=3,
        update_period=4,
        uniform_window_weights=True,
    )

    observations = [(rng.normal(size=3), rng.normal(size=2)) for _ in range(4)]
    for x, z in observations:
        adapt_nc.observe_next_point(x, z)

    np.testing.assert_allclose(
        adapt_nc.current_pcr.de.data, [z for _, z in observations[-3:]]
    )
    np.testing.assert_allclose(
        adapt_nc.current_pcr.de.last_sample_weight, np.full(3, 1.0 / 3.0)
    )


def test_uniform_weights_use_the_number_actually_available(monkeypatch):
    monkeypatch.setattr(online_adapt_nc, "MonteCarloHDR", DummyMonteCarloHDR)
    rng = np.random.default_rng(2)
    calibration_data = [(rng.normal(size=3), rng.normal(size=2)) for _ in range(4)]
    adapt_nc = online_adapt_nc.AdaptNC(
        delta=0.9,
        calibration_data=calibration_data,
        window_size=10,
        uniform_window_weights=True,
    )

    np.testing.assert_allclose(
        adapt_nc.current_pcr.de.last_sample_weight, np.full(4, 0.25)
    )


def test_prepared_scores_are_frozen_when_display_hull_margin_changes(monkeypatch):
    monkeypatch.setattr(online_adapt_nc, "MonteCarloHDR", DummyMonteCarloHDR)
    square = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
    method = online_adapt_nc.AdaptNC(
        delta=0.9,
        calibration_data=[(np.zeros(1), point) for point in square],
        initial_threshold=1.,
        update_period=10,
    )
    x, probe = np.zeros(1), np.array([1.5, 0.])
    prediction = method.prepare_prediction(x)
    np.testing.assert_allclose(prediction.volume, 16., rtol=1e-7)
    np.testing.assert_allclose(prediction.score(x, probe), 0.5, atol=1e-7)
    assert method.update(x, probe, prediction)
    assert prediction.contains(x, probe)
    np.testing.assert_allclose(prediction.score(x, probe), 0.5, atol=1e-7)
