import json

import numpy as np
import pytest

import conformal_region_designer.online.quantile_baselines as quantile_baselines
from conformal_region_designer.online.quantile_baselines import (
    DEFAULT_SCALE_FALLBACK,
    SAOCP,
    ScaleFreeOGD,
    _SAOCPExpert,
    _ScaleFreeQuantileState,
    expert_lifetime,
    pinball_loss,
    pinball_loss_gradient,
    scale_free_quantile_step,
)
from conformal_region_designer.utils.comparison import (
    json_default,
    online_baseline_summary,
    online_baselines_complete,
    run_saocp,
    run_sfogd,
)


def l2_score(_x, residual):
    return float(np.linalg.norm(residual))


def calibration(scores):
    return [(np.zeros(1), np.array([score, 0.0])) for score in scores]


def observe_scores(method, scores):
    thresholds = []
    covered = []
    for score in scores:
        thresholds.append(method.current_threshold)
        covered.append(method.observe_next_point(np.zeros(1), np.array([score, 0.0])))
    return np.asarray(thresholds), np.asarray(covered)


def reference_sfogd(scores, tau, scale, initial=0.0):
    threshold = float(initial)
    grad_norm = 0.0
    trace = []
    for score in scores:
        gradient = -tau * (score > threshold) + (1.0 - tau) * (score < threshold)
        grad_norm += gradient**2
        if grad_norm != 0:
            threshold = max(
                0.0, threshold - scale / np.sqrt(3.0 * grad_norm) * gradient
            )
        trace.append(threshold)
    return np.asarray(trace)


class ReferenceExpert:
    def __init__(self, start, scale, alpha, initial, lifetime_base):
        self.start = start
        self.scale = scale
        self.alpha = alpha
        self.yhat = initial
        self.grad_norm = 0.0
        self.lifetime = expert_lifetime(start, lifetime_base)
        self.z = 0.0
        self.wz = 0.0
        self.age = 0

    @property
    def expired(self):
        return self.age > self.lifetime

    @property
    def weight(self):
        return 0.0 if self.age == 0 else self.z / self.age * (1.0 + self.wz)

    def loss(self, score):
        return pinball_loss(score, self.yhat, 1.0 - self.alpha)

    def update(self, score, meta_loss):
        weight = self.weight
        gain = np.clip(
            (meta_loss - self.loss(score))
            / self.scale
            / max(self.alpha, 1.0 - self.alpha),
            -1.0 * (weight > 0),
            1.0,
        )
        self.z += gain
        self.wz += gain * weight
        self.age += 1
        gradient = pinball_loss_gradient(score, self.yhat, 1.0 - self.alpha)
        self.grad_norm += gradient**2
        if self.grad_norm != 0:
            self.yhat = max(
                0.0,
                self.yhat - self.scale / np.sqrt(3.0 * self.grad_norm) * gradient,
            )


def reference_saocp(scores, alpha, scale, lifetime_base=8):
    """Minimal Algorithm 1 reference with round preparation before prediction."""
    experts = {}
    time = 1

    def weights():
        if not experts:
            return {}
        prior = {
            start: 1.0 / (start**2 * (1.0 + np.floor(np.log2(start))))
            for start in experts
        }
        normalizer = sum(prior.values())
        prior = {start: value / normalizer for start, value in prior.items()}
        masses = {
            start: prior[start] * max(0.0, expert.weight)
            for start, expert in experts.items()
        }
        mass_sum = sum(masses.values())
        return (
            {start: value / mass_sum for start, value in masses.items()}
            if mass_sum > 0
            else prior
        )

    def predict():
        return sum(weights()[start] * expert.yhat for start, expert in experts.items())

    trace = []
    counts = []
    starts = []
    for score in scores:
        experts = {
            start: expert for start, expert in experts.items() if not expert.expired
        }
        initial = predict()
        experts[time] = ReferenceExpert(time, scale, alpha, initial, lifetime_base)
        prediction = predict()
        trace.append(prediction)
        counts.append(len(experts))
        starts.append(list(experts))
        meta_loss = pinball_loss(score, prediction, 1.0 - alpha)
        for expert in experts.values():
            expert.update(score, meta_loss)
        time += 1
    return np.asarray(trace), np.asarray(counts), starts


def test_pinball_loss_and_gradient_conventions():
    assert pinball_loss(3.0, 1.0, 0.9) == pytest.approx(1.8)
    assert pinball_loss(1.0, 3.0, 0.9) == pytest.approx(0.2)
    assert pinball_loss(2.0, 2.0, 0.9) == 0.0
    assert pinball_loss_gradient(3.0, 1.0, 0.9) == -0.9
    assert pinball_loss_gradient(1.0, 3.0, 0.9) == pytest.approx(0.1)
    assert pinball_loss_gradient(2.0, 2.0, 0.9) == 0.0


def test_scale_free_one_step_and_multi_step_updates():
    threshold, grad_norm = scale_free_quantile_step(0.0, 0.0, 2.0, 0.9, 3.0)
    assert grad_norm == pytest.approx(0.81)
    assert threshold == pytest.approx(3.0 / np.sqrt(3.0))

    scores = np.array([2.0, 0.0, 4.0, 1.0, 1.0])
    method = ScaleFreeOGD(l2_score, 0.9, max_scale=3.0)
    observed = []
    for score in scores:
        method.observe_next_point(np.zeros(1), np.array([score, 0.0]))
        observed.append(method.current_threshold)
    np.testing.assert_allclose(observed, reference_sfogd(scores, 0.9, 3.0))


def test_sfogd_frozen_upstream_parity_trace():
    scores = np.array([0.0, 2.5, 0.4, 3.1, 1.2, 0.8, 4.0, 0.0])
    method = ScaleFreeOGD(l2_score, 0.85, max_scale=2.75)
    observed = []
    for score in scores:
        method.observe_next_point(np.zeros(1), np.array([score, 0.0]))
        observed.append(method.current_threshold)
    expected = reference_sfogd(scores, tau=0.85, scale=2.75)
    np.testing.assert_allclose(observed, expected, rtol=1e-14, atol=1e-14)


def test_saocp_frozen_upstream_parity_before_any_expert_expires():
    # Salesforce and Algorithm 1 agree until the first expiration. Expiration
    # rounds intentionally follow Algorithm 1's single-prediction sequencing.
    scores = np.array([0.2, 1.4, 0.0, 2.1, 0.7, 3.0])
    expected, expected_counts, expected_starts = reference_saocp(
        scores, alpha=0.1, scale=3.0, lifetime_base=100
    )
    method = SAOCP(l2_score, 0.9, lifetime=100, max_scale=3.0)
    observed = []
    counts = []
    starts = []
    for score in scores:
        observed.append(method.current_threshold)
        counts.append(method.active_expert_count)
        starts.append(method.active_expert_start_times)
        method.observe_next_point(np.zeros(1), np.array([score, 0.0]))
    np.testing.assert_allclose(observed, expected, rtol=1e-14, atol=1e-14)
    np.testing.assert_array_equal(counts, expected_counts)
    assert starts == expected_starts


@pytest.mark.parametrize("method_cls", [ScaleFreeOGD, SAOCP])
def test_calibration_warm_start_matches_sequential_updates(method_cls):
    scores = [0.2, 1.5, 0.0, 2.0]
    warm = method_cls(l2_score, 0.9, calibration(scores), max_scale=4.0)
    replay = method_cls(l2_score, 0.9, max_scale=4.0)
    observe_scores(replay, scores)
    assert warm.current_threshold == pytest.approx(replay.current_threshold)
    assert warm.current_obs == 0
    assert warm.coverage_history == []


@pytest.mark.parametrize("method_cls", [ScaleFreeOGD, SAOCP])
def test_calibration_scale_and_fallbacks(method_cls):
    method = method_cls(l2_score, 0.9, calibration([0.0, 2.0, 1.0]))
    assert method.params["scale"] == pytest.approx(2.0 * np.sqrt(3.0))
    empty = method_cls(l2_score, 0.9, [])
    zeros = method_cls(l2_score, 0.9, calibration([0.0, 0.0]))
    nonfinite_scale = method_cls(l2_score, 0.9, calibration([1.0]), max_scale=np.inf)
    assert empty.params["scale"] == DEFAULT_SCALE_FALLBACK
    assert zeros.params["scale"] == DEFAULT_SCALE_FALLBACK
    assert nonfinite_scale.params["scale"] == DEFAULT_SCALE_FALLBACK
    assert np.isfinite(empty.current_threshold)
    assert np.isfinite(zeros.current_threshold)


@pytest.mark.parametrize("method_cls", [ScaleFreeOGD, SAOCP])
@pytest.mark.parametrize("scores", [[0.0] * 20, [1.0] * 20, [0.0] * 10 + [10.0] * 10])
def test_streams_are_finite_nonnegative_and_deterministic(method_cls, scores):
    first = method_cls(l2_score, 0.9, calibration([0.0, 1.0]))
    second = method_cls(l2_score, 0.9, calibration([0.0, 1.0]))
    first_trace, first_covered = observe_scores(first, scores)
    second_trace, second_covered = observe_scores(second, scores)
    assert np.all(np.isfinite(first_trace))
    assert np.all(first_trace >= 0.0)
    np.testing.assert_array_equal(first_trace, second_trace)
    np.testing.assert_array_equal(first_covered, second_covered)


def test_expert_lifetimes_for_odd_and_even_starts():
    assert expert_lifetime(1, 8) == 8
    assert expert_lifetime(2, 8) == 16
    assert expert_lifetime(3, 8) == 8
    assert expert_lifetime(4, 8) == 32
    assert expert_lifetime(12, 8) == 32


def test_expiration_boundary_is_strict_and_removal_matches_upstream():
    expert = _SAOCPExpert.create(1, 0.0, 1.0, 0.9, lifetime_base=2)
    expert.age = expert.lifetime
    assert not expert.expired
    expert.age += 1
    assert expert.expired

    method = SAOCP(l2_score, 0.9, lifetime=1, max_scale=1.0)
    observe_scores(method, [1.0, 1.0])
    assert 1 in method.experts
    observe_scores(method, [1.0])
    assert 1 not in method.experts


def test_expiration_round_uses_prediction_threshold_for_meta_loss(monkeypatch):
    method = SAOCP(l2_score, 0.9, lifetime=1, max_scale=2.0)
    observe_scores(method, [1.0, 0.0])
    assert method.experts[1].expired

    loss_calls = []
    original_pinball_loss = quantile_baselines.pinball_loss

    def recording_pinball_loss(y, yhat, tau):
        loss_calls.append((y, yhat, tau))
        return original_pinball_loss(y, yhat, tau)

    monkeypatch.setattr(quantile_baselines, "pinball_loss", recording_pinball_loss)
    prediction = method.current_threshold
    assert 1 not in method.experts
    method._update_score(0.5)

    # The meta-loss is evaluated before individual expert losses.
    assert loss_calls[0][1] == prediction


def test_round_preparation_prunes_then_initializes_exactly_one_expert():
    low_expired = SAOCP(l2_score, 0.9, lifetime=1, max_scale=2.0)
    high_expired = SAOCP(l2_score, 0.9, lifetime=1, max_scale=2.0)
    observe_scores(low_expired, [1.0, 0.0])
    observe_scores(high_expired, [1.0, 0.0])
    assert low_expired.experts[1].expired
    assert high_expired.experts[1].expired
    high_expired.experts[1].state.threshold = 1e6

    next_start = low_expired.time
    low_prediction = low_expired.current_threshold
    high_prediction = high_expired.current_threshold

    assert 1 not in low_expired.experts
    assert 1 not in high_expired.experts
    assert low_prediction == pytest.approx(high_prediction)
    assert low_expired.experts[next_start].threshold == pytest.approx(low_prediction)
    assert high_expired.experts[next_start].threshold == pytest.approx(high_prediction)
    assert low_expired.active_expert_start_times.count(next_start) == 1


def test_repeated_threshold_reads_are_idempotent():
    method = SAOCP(l2_score, 0.9, lifetime=1, max_scale=2.0)
    time = method.time
    first = method.current_threshold
    starts = method.active_expert_start_times
    second = method.current_threshold
    _, region_threshold = method.get_current_region()

    assert first == second == region_threshold
    assert method.time == time
    assert method.active_expert_start_times == starts == [time]


def test_update_without_threshold_read_prepares_one_consistent_round(monkeypatch):
    method = SAOCP(l2_score, 0.9, lifetime=1, max_scale=2.0)
    loss_calls = []
    original_pinball_loss = quantile_baselines.pinball_loss

    def recording_pinball_loss(y, yhat, tau):
        loss_calls.append((y, yhat, tau))
        return original_pinball_loss(y, yhat, tau)

    monkeypatch.setattr(quantile_baselines, "pinball_loss", recording_pinball_loss)
    method._update_score(1.0)

    assert method.time == 2
    assert method.active_expert_start_times == [1]
    assert method.experts[1].age == 1
    assert loss_calls[0][1] == 0.0
    assert method._prepared_threshold is None


def test_saocp_expert_uses_shared_scale_free_update():
    expert = _SAOCPExpert.create(3, 1.25, 2.5, 0.9, lifetime_base=8)
    shared = _ScaleFreeQuantileState(1.25, 2.5, 0.9)
    for score in [0.0, 3.0, 1.0, 4.0]:
        expert.update(score, expert.loss(score), delta=0.9)
        shared.update(score)
        assert expert.threshold == pytest.approx(shared.threshold)
        assert expert.squared_gradient_norm == pytest.approx(
            shared.squared_gradient_norm
        )


def test_saocp_prior_weight_normalization_and_fallback():
    method = SAOCP(l2_score, 0.9, lifetime=8, max_scale=1.0)
    method.experts = {
        start: _SAOCPExpert.create(start, float(start), 1.0, 0.9, 8)
        for start in (1, 2, 3)
    }
    fallback = method.aggregate_weights()
    assert sum(fallback.values()) == pytest.approx(1.0)
    assert fallback[1] > fallback[2] > fallback[3]

    method.experts[2].age = 1
    method.experts[2].z = 2.0
    positive = method.aggregate_weights()
    assert positive == {1: 0.0, 2: 1.0, 3: 0.0}


@pytest.mark.parametrize("method_cls", [ScaleFreeOGD, SAOCP])
def test_prediction_before_update_timing(method_cls):
    low = method_cls(l2_score, 0.9, calibration([1.0]), max_scale=2.0)
    high = method_cls(l2_score, 0.9, calibration([1.0]), max_scale=2.0)
    low_threshold = low.current_threshold
    high_threshold = high.current_threshold
    low.observe_next_point(np.zeros(1), np.array([0.0, 0.0]))
    high.observe_next_point(np.zeros(1), np.array([10.0, 0.0]))
    assert low_threshold == high_threshold
    assert low.current_threshold != high.current_threshold


def test_params_are_json_serializable():
    sfogd = ScaleFreeOGD(l2_score, calibration_data=calibration([1.0]))
    saocp = SAOCP(l2_score, calibration_data=calibration([1.0]))
    json.dumps(sfogd.params, default=json_default)
    json.dumps(saocp.params, default=json_default)


@pytest.mark.parametrize(
    ("runner", "method"),
    [(run_sfogd, "sfogd"), (run_saocp, "saocp")],
)
def test_comparison_runner_schema_timing_area_and_serialization(runner, method):
    X_stream = np.zeros((4, 1))
    residuals = np.array([[0.0, 0.0], [2.0, 0.0], [0.5, 0.0], [3.0, 0.0]])
    result = runner(
        X_stream,
        residuals,
        calibration([1.0, 1.5]),
        delta=0.9,
        max_scale=2.0,
    )
    required = {
        "thresholds",
        "prediction_thresholds",
        "coverage",
        "volumes",
        "covered",
        "runtime",
        "step_mean_ms",
        "params",
    }
    assert required <= result.keys()
    for key in ("thresholds", "coverage", "volumes", "covered"):
        assert len(result[key]) == len(residuals)
    np.testing.assert_allclose(result["volumes"], np.pi * result["thresholds"] ** 2)
    expected_covered = (
        np.linalg.norm(residuals, axis=1) <= result["prediction_thresholds"]
    )
    np.testing.assert_array_equal(result["covered"], expected_covered)
    np.testing.assert_allclose(
        result["coverage"],
        np.cumsum(expected_covered) / np.arange(1, len(residuals) + 1),
    )
    assert result["runtime"] >= 0.0
    assert result["step_mean_ms"] >= 0.0
    assert result["params"]["threshold_timing"] == "post_update"
    assert result["params"]["coverage_timing"] == "pre_update_prediction"
    json.dumps(result, default=json_default)

    summary = online_baseline_summary(method, result)
    assert set(summary) == {
        f"{method}_final_coverage",
        f"{method}_final_threshold",
        f"{method}_mean_volume",
        f"{method}_runtime",
        f"{method}_step_mean_ms",
        f"{method}_inf_thresholds",
    }


def test_old_summary_is_incomplete_until_both_online_baselines_are_present():
    summary = {"delta": 0.9, "dtaci_final_coverage": 0.9}
    assert not online_baselines_complete(summary)
    for method in ("sfogd", "saocp"):
        summary.update(
            {
                f"{method}_final_coverage": 0.9,
                f"{method}_final_threshold": 1.0,
                f"{method}_mean_volume": np.pi,
                f"{method}_runtime": 0.1,
                f"{method}_step_mean_ms": 0.01,
                f"{method}_inf_thresholds": 0,
            }
        )
    assert online_baselines_complete(summary)
