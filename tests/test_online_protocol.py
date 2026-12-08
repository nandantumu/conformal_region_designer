import numpy as np
import pytest

from conformal_region_designer.online.adaptnc import AdaptNC
from conformal_region_designer.online.dtaci import DtACI
from conformal_region_designer.online.quantile_baselines import SAOCP, ScaleFreeOGD
from conformal_region_designer.utils.comparison import (
    ADAPTNC_IMPLEMENTATION_VERSION,
    run_adaptnc,
    run_splitcp,
)


class _FakeRegion:
    def __init__(self, center):
        self.center = np.asarray(center, dtype=float)
        self.target_score = 1.0
        self.shapes = [self]

    def calculate_scores(self, values):
        values = np.atleast_2d(values)
        return np.linalg.norm(values - self.center, axis=1)

    def set_score_margin(self, target_score):
        self.target_score = float(target_score)

    def volume(self):
        return float(np.pi * self.target_score**2)


def _install_fake_refit(monkeypatch):
    def fit_current_region(self, z_values, **_kwargs):
        center = np.mean(np.asarray(z_values), axis=0)
        self._score_region = _FakeRegion(center)
        self.current_pcr = _FakeRegion(center)

    monkeypatch.setattr(AdaptNC, "_fit_current_region", fit_current_region)


def _calibration():
    x = np.zeros(1)
    return [
        (x.copy(), np.array([-1.0, 0.0])),
        (x.copy(), np.array([1.0, 0.0])),
        (x.copy(), np.array([0.0, -1.0])),
        (x.copy(), np.array([0.0, 1.0])),
    ]


def _make_adaptnc(monkeypatch, *, uniform=False):
    _install_fake_refit(monkeypatch)
    return AdaptNC(
        delta=0.9,
        gamma_candidates=[0.002, 0.02, 0.2],
        window_size=3,
        calibration_data=_calibration(),
        update_period=1,
        uniform_window_weights=uniform,
    )


def test_dtaci_initial_weights_are_gamma_keyed_and_independent():
    gammas = [0.2, 0.002, 0.02]
    supplied = {0.002: 2.0, 0.02: 3.0, 0.2: 5.0}
    controller = DtACI(
        score_fn=lambda _x, z: float(z[0]),
        gamma_candidates=gammas,
        initial_expert_weights=supplied,
    )

    np.testing.assert_allclose(controller.normalized_expert_weights, [0.5, 0.2, 0.3])
    assert controller.expert_weight_mapping() == {
        0.2: pytest.approx(0.5),
        0.002: pytest.approx(0.2),
        0.02: pytest.approx(0.3),
    }
    controller.w_t[0] = 0.0
    assert supplied == {0.002: 2.0, 0.02: 3.0, 0.2: 5.0}


def test_dtaci_weight_validation_and_fresh_initialization():
    kwargs = {
        "score_fn": lambda _x, z: float(z[0]),
        "gamma_candidates": [0.1, 0.2],
    }
    fresh = DtACI(**kwargs)
    np.testing.assert_allclose(fresh.normalized_expert_weights, [0.5, 0.5])

    with pytest.raises(ValueError, match="gamma grid does not match"):
        DtACI(**kwargs, initial_expert_weights={0.1: 1.0, 0.3: 1.0})
    with pytest.raises(ValueError, match="finite and nonnegative"):
        DtACI(**kwargs, initial_expert_weights={0.1: -1.0, 0.2: 2.0})
    with pytest.raises(ValueError, match="positive total mass"):
        DtACI(**kwargs, initial_expert_weights={0.1: 0.0, 0.2: 0.0})


def test_adaptnc_refit_is_next_round_and_transfers_weights(monkeypatch):
    low = _make_adaptnc(monkeypatch)
    high = _make_adaptnc(monkeypatch)
    x = np.zeros(1)

    low_prediction = low.prepare_prediction(x)
    high_prediction = high.prepare_prediction(x)
    probe = np.array([2.0, 0.0])
    assert low_prediction.threshold == high_prediction.threshold
    assert low_prediction.score(x, probe) == high_prediction.score(x, probe)

    old_low = low.dtaci
    old_high = high.dtaci
    low_covered = low_prediction.contains(x, np.array([0.0, 0.0]))
    high_covered = high_prediction.contains(x, np.array([10.0, 0.0]))
    assert (
        low.update(x, np.array([0.0, 0.0]), low_prediction, replay=True) is low_covered
    )
    assert (
        high.update(x, np.array([10.0, 0.0]), high_prediction, replay=True)
        is high_covered
    )
    assert low_prediction.contains(x, np.array([0.0, 0.0])) is low_covered
    assert high_prediction.contains(x, np.array([10.0, 0.0])) is high_covered

    assert old_low.observe_call_count == old_high.observe_call_count == 1
    assert low.dtaci.observe_call_count == high.dtaci.observe_call_count == 1
    for method in (low, high):
        transfer = method.last_dtaci_weight_transfer
        np.testing.assert_array_equal(
            transfer["before_replacement"], transfer["after_initialization"]
        )
        assert np.isclose(np.sum(transfer["after_initialization"]), 1.0)
        assert np.all(transfer["after_initialization"] >= 0.0)
        assert not np.shares_memory(
            transfer["before_replacement"], transfer["after_initialization"]
        )
    assert not np.shares_memory(old_low.w_t, low.dtaci.w_t)
    old_weights = old_low.w_t.copy()
    low.dtaci.w_t[0] *= 0.5
    np.testing.assert_array_equal(old_low.w_t, old_weights)

    low_next = low.prepare_prediction(x)
    high_next = high.prepare_prediction(x)
    assert low_next.score(x, probe) != high_next.score(x, probe)


@pytest.mark.parametrize("uniform", [False, True])
def test_adaptnc_no_replay_updates_controller_once(monkeypatch, uniform):
    method = _make_adaptnc(monkeypatch, uniform=uniform)
    x = np.zeros(1)
    prediction = method.prepare_prediction(x)
    assert method.prepare_prediction(x) is prediction
    old_controller = method.dtaci
    old_history_length = len(old_controller.score_history)

    covered = prediction.contains(x, np.array([3.0, 0.0]))
    assert method.update(x, np.array([3.0, 0.0]), prediction, replay=False) is covered
    assert method.dtaci is old_controller
    assert old_controller.observe_call_count == 1
    assert len(old_controller.score_history) == old_history_length + 1
    assert method.last_dtaci_weight_transfer is None
    assert method.prepare_prediction(x) is not prediction


@pytest.mark.parametrize("method_cls", [ScaleFreeOGD, SAOCP])
def test_quantile_methods_use_cached_prediction_before_update(method_cls):
    calibration = [(np.zeros(1), np.array([1.0, 0.0]))]
    low = method_cls(
        lambda _x, z: float(np.linalg.norm(z)),
        delta=0.9,
        calibration_data=calibration,
        max_scale=2.0,
    )
    high = method_cls(
        lambda _x, z: float(np.linalg.norm(z)),
        delta=0.9,
        calibration_data=calibration,
        max_scale=2.0,
    )
    x = np.zeros(1)
    low_prediction = low.prepare_prediction(x)
    high_prediction = high.prepare_prediction(x)
    assert low_prediction.threshold == high_prediction.threshold

    low.update(x, np.array([0.0, 0.0]), low_prediction)
    high.update(x, np.array([10.0, 0.0]), high_prediction)
    assert low.current_threshold != high.current_threshold


def test_reporting_keeps_post_update_state_and_explicit_prediction_fields(monkeypatch):
    _install_fake_refit(monkeypatch)
    x_stream = np.zeros((2, 1))
    residuals = np.array([[0.0, 0.0], [2.0, 0.0]])
    result = run_adaptnc(
        x_stream,
        residuals,
        _calibration(),
        delta=0.9,
        replay=False,
        gamma_candidates=[0.002, 0.02, 0.2],
        window_size=3,
        update_period=1,
    )

    assert result["params"]["implementation_version"] == ADAPTNC_IMPLEMENTATION_VERSION
    assert result["params"]["online_protocol"] == "predict_observe_evaluate_update"
    assert result["params"]["threshold_timing"] == "post_update"
    assert result["params"]["prediction_threshold_timing"] == "pre_update"
    np.testing.assert_array_equal(
        result["covered"],
        [
            residuals[t, 0] <= result["prediction_thresholds"][t]
            for t in range(len(residuals))
        ],
    )
    assert result["prediction_volumes"].shape == result["volumes"].shape


def test_static_splitcp_exposes_the_common_prediction_metadata():
    residuals = np.array([[0.0, 0.0], [2.0, 0.0]])
    calibration = np.array([[0.5, 0.0], [1.0, 0.0], [1.5, 0.0]])
    result = run_splitcp(residuals, calibration, delta=0.5)

    np.testing.assert_array_equal(result["prediction_thresholds"], result["thresholds"])
    np.testing.assert_array_equal(result["prediction_volumes"], result["volumes"])
    assert result["params"]["online_protocol"] == "predict_observe_evaluate_update"
