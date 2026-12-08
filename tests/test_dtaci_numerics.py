import numpy as np

from conformal_region_designer.online.aci_baselines import ACI_GAMMAS
from conformal_region_designer.online.dtaci import DtACI


def _dtaci() -> DtACI:
    return DtACI(
        score_fn=lambda _x, z: float(z[0]),
        delta=0.9,
        gamma_candidates=ACI_GAMMAS,
        window_size=75,
    )


def test_dtaci_weight_update_preserves_original_probability_ratios():
    dtaci = _dtaci()
    dtaci.w_t = np.linspace(1.0, 2.0, dtaci.num_experts)
    losses = np.linspace(0.1, 0.8, dtaci.num_experts)

    old_updated = dtaci.w_t * np.exp(-dtaci.eta * losses)
    old_total = np.sum(old_updated)
    old_smoothed = (1.0 - dtaci.sigma) * old_updated + (
        old_total * dtaci.sigma / dtaci.num_experts
    )
    expected_probabilities = old_smoothed / np.sum(old_smoothed)

    dtaci._update_weights(losses)

    np.testing.assert_allclose(
        dtaci.normalized_expert_weights,
        expected_probabilities,
        rtol=1e-14,
        atol=1e-16,
    )
    assert np.isclose(np.sum(dtaci.w_t), 1.0)


def test_dtaci_weight_update_recovers_from_subnormal_common_scale():
    dtaci = _dtaci()
    dtaci.w_t = np.full(dtaci.num_experts, np.nextafter(0.0, 1.0))

    dtaci._update_weights(np.ones(dtaci.num_experts))

    np.testing.assert_allclose(
        dtaci.normalized_expert_weights,
        np.full(dtaci.num_experts, 1.0 / dtaci.num_experts),
    )
    assert np.all(np.isfinite(dtaci.w_t))
    assert np.all(dtaci.w_t > 0.0)


def test_long_no_replay_style_stream_keeps_dtaci_state_finite():
    dtaci = _dtaci()
    rng = np.random.default_rng(61538)
    x = np.zeros(1)

    for score in rng.normal(size=7000):
        dtaci.observe_score(
            x,
            np.array([score]),
            float(score),
            dtaci.current_threshold,
        )

    assert np.all(np.isfinite(dtaci.w_t))
    assert np.isclose(np.sum(dtaci.w_t), 1.0)
    assert np.isfinite(dtaci.current_miscoverage_rate_t)
    assert not np.isnan(dtaci.current_threshold)


def test_coverage_target_preserves_error_rank_tie():
    dtaci = DtACI(lambda x, z: float(z), delta=0.90, gamma_candidates=[0.02])
    # In the original error-rate formulation beta=0.10 is an error at the
    # initial alpha=0.10. Naively subtracting 0.90 in binary flips this tie.
    dtaci._update_expert_thresholds(0.10)
    np.testing.assert_allclose(dtaci.miscoverage_rate_t, [0.10 + 0.02 * (0.10 - 1)])
