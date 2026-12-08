import json

import numpy as np
import pytest

import conformal_region_designer.online.adaptnc as online_adapt_nc
from conformal_region_designer.online.dtaci import DtACI
from conformal_region_designer.utils import comparison


CURRENT_GAMMAS = np.asarray(comparison.DEFAULT_GAMMAS, dtype=float)


def _probability_mapping(gammas, probabilities):
    return {
        float(gamma): float(probability)
        for gamma, probability in zip(gammas, probabilities)
    }


def _independent_mixture(gammas, probabilities, history_length, rho):
    gammas = np.asarray(gammas, dtype=float)
    probabilities = np.asarray(probabilities, dtype=float)
    probabilities = probabilities / probabilities.sum()
    memory_rates = rho * gammas / gammas.max()
    ages = np.arange(history_length - 1, -1, -1, dtype=float)
    kernels = []
    for memory_rate in memory_rates:
        if memory_rate == 1.0:
            kernel = np.zeros(history_length)
            kernel[-1] = 1.0
        else:
            kernel = (1.0 - memory_rate) ** ages
            kernel /= kernel.sum()
        kernels.append(kernel)
    kernels = np.asarray(kernels)
    return memory_rates, kernels, probabilities @ kernels


def test_current_grid_has_exact_safe_ratio_preserving_memory_rates():
    probabilities = np.full(len(CURRENT_GAMMAS), 1.0 / len(CURRENT_GAMMAS))
    result = online_adapt_nc.compute_ratio_preserving_history_weights(
        CURRENT_GAMMAS,
        _probability_mapping(CURRENT_GAMMAS, probabilities),
        history_length=9,
    )
    expected = np.asarray(
        [1 / 512, 1 / 256, 1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1]
    )
    np.testing.assert_array_equal(result.score_memory_rates, expected)
    ratios = result.score_memory_rates[:, None] / result.score_memory_rates[None, :]
    gamma_ratios = CURRENT_GAMMAS[:, None] / CURRENT_GAMMAS[None, :]
    np.testing.assert_allclose(ratios, gamma_ratios, rtol=1e-15)


@pytest.mark.parametrize("rho", [0.05, 0.4, 0.999])
def test_ratio_preservation_for_smaller_global_scales(rho):
    result = online_adapt_nc.compute_ratio_preserving_history_weights(
        CURRENT_GAMMAS,
        _probability_mapping(CURRENT_GAMMAS, np.ones(len(CURRENT_GAMMAS))),
        history_length=5,
        rho=rho,
    )
    np.testing.assert_allclose(
        result.score_memory_rates / result.score_memory_rates[-1],
        CURRENT_GAMMAS / CURRENT_GAMMAS[-1],
        rtol=1e-15,
    )
    assert np.all(result.score_memory_rates > 0.0)
    assert np.all(result.score_memory_rates <= rho)


def test_kernels_are_individually_normalized_before_mixing():
    probabilities = np.arange(1, len(CURRENT_GAMMAS) + 1, dtype=float)
    probabilities /= probabilities.sum()
    result = online_adapt_nc.compute_ratio_preserving_history_weights(
        CURRENT_GAMMAS,
        _probability_mapping(CURRENT_GAMMAS, probabilities),
        history_length=17,
    )
    assert np.all(np.isfinite(result.expert_kernels))
    assert np.all(result.expert_kernels >= 0.0)
    np.testing.assert_allclose(result.expert_kernels.sum(axis=1), 1.0)
    np.testing.assert_allclose(
        (probabilities[:, None] * result.expert_kernels).sum(axis=1),
        probabilities,
    )
    assert np.all(result.history_weights >= 0.0)
    assert result.history_weights.sum() == pytest.approx(1.0)
    assert result.effective_sample_size == pytest.approx(
        1.0 / np.sum(result.history_weights**2)
    )
    assert 1.0 <= result.effective_sample_size <= 17.0


def test_fastest_kernel_is_newest_point_mass_and_one_hot_is_exact():
    probabilities = np.zeros(len(CURRENT_GAMMAS))
    probabilities[-1] = 1.0
    result = online_adapt_nc.compute_ratio_preserving_history_weights(
        CURRENT_GAMMAS,
        _probability_mapping(CURRENT_GAMMAS, probabilities),
        history_length=8,
    )
    expected = np.zeros(8)
    expected[-1] = 1.0
    np.testing.assert_array_equal(result.expert_kernels[-1], expected)
    np.testing.assert_array_equal(result.history_weights, expected)


def test_history_length_one_and_oldest_to_newest_age_order():
    probabilities = np.full(len(CURRENT_GAMMAS), 1.0 / len(CURRENT_GAMMAS))
    singleton = online_adapt_nc.compute_ratio_preserving_history_weights(
        CURRENT_GAMMAS,
        _probability_mapping(CURRENT_GAMMAS, probabilities),
        history_length=1,
    )
    np.testing.assert_array_equal(singleton.history_weights, [1.0])

    result = online_adapt_nc.compute_ratio_preserving_history_weights(
        [0.25, 1.0],
        {0.25: 1.0, 1.0: 0.0},
        history_length=4,
    )
    assert result.history_weights[-1] > result.history_weights[0]
    expected_ages = np.array([3.0, 2.0, 1.0, 0.0])
    expected = 0.25 * (0.75**expected_ages)
    expected /= expected.sum()
    np.testing.assert_allclose(result.history_weights, expected)


def test_larger_memory_rate_has_shorter_memory():
    result = online_adapt_nc.compute_ratio_preserving_history_weights(
        [0.1, 1.0],
        {0.1: 0.5, 1.0: 0.5},
        history_length=20,
    )
    ages = np.arange(19, -1, -1, dtype=float)
    slow, fast = result.expert_kernels
    assert fast[-1] >= slow[-1]
    assert np.dot(fast, ages) <= np.dot(slow, ages)


def test_large_history_and_small_rho_are_numerically_stable():
    probabilities = np.full(len(CURRENT_GAMMAS), 1.0 / len(CURRENT_GAMMAS))
    result = online_adapt_nc.compute_ratio_preserving_history_weights(
        CURRENT_GAMMAS,
        _probability_mapping(CURRENT_GAMMAS, probabilities),
        history_length=100_000,
        rho=1e-12,
    )
    assert np.all(np.isfinite(result.history_weights))
    assert np.all(result.history_weights >= 0.0)
    assert result.history_weights.sum() == pytest.approx(1.0)


@pytest.mark.parametrize("rho", [0.0, -0.1, 1.1, np.inf, np.nan])
def test_invalid_rho_fails(rho):
    with pytest.raises(ValueError, match="rho"):
        online_adapt_nc.compute_ratio_preserving_history_weights(
            [0.1], {0.1: 1.0}, 2, rho=rho
        )


@pytest.mark.parametrize(
    ("gammas", "probabilities", "history_length", "match"),
    [
        ([0.0], {0.0: 1.0}, 2, "strictly positive"),
        ([np.inf], {np.inf: 1.0}, 2, "finite"),
        ([0.1, 0.1], {0.1: 1.0}, 2, "duplicates"),
        ([0.1], {0.2: 1.0}, 2, "gamma grid"),
        ([0.1], {0.1: -1.0}, 2, "nonnegative"),
        ([0.1], {0.1: 0.0}, 2, "positive total"),
        ([0.1], {0.1: np.nan}, 2, "finite"),
        ([0.1], {0.1: 1.0}, 0, "at least one"),
    ],
)
def test_invalid_weighting_inputs_fail(gammas, probabilities, history_length, match):
    with pytest.raises(ValueError, match=match):
        online_adapt_nc.compute_ratio_preserving_history_weights(
            gammas, probabilities, history_length
        )


class _RecordingMonteCarloHDR:
    def __init__(self, *args, **kwargs):
        self.last_sample_weight = None
        self.data = None

    def fit(self, values, delta, *, sample_weight=None):
        self.data = np.asarray(values)
        self.last_sample_weight = np.asarray(sample_weight)

    def generate_points(self, _delta):
        return self.data


def _calibration():
    angles = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    return [(np.zeros(1), np.array([np.cos(angle), np.sin(angle)])) for angle in angles]


@pytest.mark.parametrize("replay", [False, True])
def test_refit_uses_pre_replacement_snapshot_and_exact_mixture(monkeypatch, replay):
    monkeypatch.setattr(online_adapt_nc, "MonteCarloHDR", _RecordingMonteCarloHDR)
    method = online_adapt_nc.AdaptNC(
        delta=0.9,
        gamma_candidates=CURRENT_GAMMAS,
        calibration_data=_calibration(),
        update_period=3,
        window_size=3,
    )
    original_gammas = method.dtaci.gamma_candidates.copy()
    observations = [
        np.array([0.1, 0.0]),
        np.array([0.3, 0.2]),
        np.array([1.5, -0.2]),
    ]
    for observation in observations:
        method.observe_next_point(np.zeros(1), observation, replay=replay)

    snapshot = method.last_score_weight_probability_snapshot
    memory_rates, kernels, expected = _independent_mixture(
        original_gammas, snapshot, len(observations), rho=1.0
    )
    np.testing.assert_allclose(method.current_pcr.de.last_sample_weight, expected)
    np.testing.assert_allclose(
        method.last_history_weight_result.expert_kernels, kernels
    )
    np.testing.assert_allclose(method.score_memory_rates, memory_rates)
    np.testing.assert_array_equal(method.dtaci.gamma_candidates, original_gammas)
    assert method.score_weight_update_times == [3]
    assert method.score_weight_effective_sample_sizes == pytest.approx(
        [1.0 / np.sum(expected**2)]
    )
    assert method.score_weight_maxima == pytest.approx([np.max(expected)])
    if replay:
        transfer = method.last_dtaci_weight_transfer
        np.testing.assert_allclose(transfer["before_replacement"], snapshot)
        np.testing.assert_allclose(transfer["after_initialization"], snapshot)
        unchanged_fit_weights = method.current_pcr.de.last_sample_weight.copy()
        method.dtaci.w_t[0] *= 0.5
        np.testing.assert_array_equal(
            method.current_pcr.de.last_sample_weight, unchanged_fit_weights
        )
    else:
        assert method.dtaci is not None


def test_uniform_window_bypasses_ratio_preserving_mixture(monkeypatch):
    monkeypatch.setattr(online_adapt_nc, "MonteCarloHDR", _RecordingMonteCarloHDR)
    method = online_adapt_nc.AdaptNC(
        delta=0.9,
        gamma_candidates=CURRENT_GAMMAS,
        calibration_data=_calibration(),
        update_period=3,
        window_size=3,
        uniform_window_weights=True,
    )
    for value in (0.0, 1.0, 2.0):
        method.observe_next_point(np.zeros(1), np.array([value, 0.1]), replay=False)
    np.testing.assert_allclose(
        method.current_pcr.de.last_sample_weight, [1 / 3, 1 / 3, 1 / 3]
    )
    assert method.last_history_weight_result is None
    assert method.score_weight_effective_sample_sizes == []


def test_dtaci_trace_and_gamma_grid_are_unchanged_by_history_helper():
    def score_fn(_x, z):
        return float(z[0])

    scores = [0.2, 0.8, 0.4, 1.2]
    baseline = DtACI(score_fn=score_fn, gamma_candidates=CURRENT_GAMMAS, window_size=4)
    checked = DtACI(score_fn=score_fn, gamma_candidates=CURRENT_GAMMAS, window_size=4)
    for score in scores:
        online_adapt_nc.compute_ratio_preserving_history_weights(
            checked.gamma_candidates,
            checked.expert_weight_mapping(),
            history_length=4,
        )
        baseline.observe_next_point(np.zeros(1), np.array([score]))
        checked.observe_next_point(np.zeros(1), np.array([score]))
    np.testing.assert_array_equal(checked.gamma_candidates, CURRENT_GAMMAS)
    np.testing.assert_allclose(checked.w_t, baseline.w_t)
    np.testing.assert_allclose(checked.miscoverage_rate_t, baseline.miscoverage_rate_t)
    assert checked.current_threshold == baseline.current_threshold


def test_result_diagnostics_and_metadata_are_json_serializable(monkeypatch):
    monkeypatch.setattr(online_adapt_nc, "MonteCarloHDR", _RecordingMonteCarloHDR)
    residuals = np.array([[0.1, 0.0], [0.2, 0.1], [1.0, 0.0], [0.0, 1.0]])
    result = comparison.run_adaptnc(
        np.zeros((len(residuals), 1)),
        residuals,
        _calibration(),
        gamma_candidates=CURRENT_GAMMAS,
        window_size=2,
        update_period=2,
        replay=False,
    )
    params = result["params"]
    assert (
        params["historical_weighting"]
        == "ratio_preserving_normalized_geometric_mixture"
    )
    assert (
        params["history_weighting_implementation_version"]
        == online_adapt_nc.HISTORY_WEIGHTING_IMPLEMENTATION_VERSION
    )
    np.testing.assert_array_equal(params["gamma_candidates"], CURRENT_GAMMAS)
    np.testing.assert_allclose(
        params["score_memory_rates"], CURRENT_GAMMAS / CURRENT_GAMMAS.max()
    )
    assert len(result["score_weight_effective_sample_sizes"]) == 2
    json.dumps(result, default=comparison.json_default)
