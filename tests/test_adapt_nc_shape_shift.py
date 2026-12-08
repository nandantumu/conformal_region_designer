from typing import Optional

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import conformal_region_designer.online.adaptnc as online_adapt_nc


# Geometry helpers


def sample_point_in_equilateral_triangle(
    side_length: float = 1.0, rng: Optional[np.random.Generator] = None
) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng()
    height = np.sqrt(3) / 2 * side_length
    v1 = np.array([0.0, 2 * height / 3])
    v2 = np.array([0.5 * side_length, -height / 3])
    v3 = np.array([-0.5 * side_length, -height / 3])
    u = rng.random()
    v = rng.random()
    if u + v > 1:
        u = 1 - u
        v = 1 - v
    return v1 + u * (v2 - v1) + v * (v3 - v1)


def sample_point_in_square(
    side_length: float = 2.0, rng: Optional[np.random.Generator] = None
) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng()
    half = side_length / 2
    return rng.uniform(-half, half, size=2)


def generate_shape_shift_stream(
    n_points: int = 1200, transition_steps: int = 400, seed: int = 0
):
    """Generate an R^3 -> R^2 stream with a triangle-to-square shift."""
    rng = np.random.default_rng(seed)
    triangle_steps = n_points // 3
    transition_steps = min(transition_steps, n_points - triangle_steps)
    square_steps = n_points - triangle_steps - transition_steps

    x_stream = np.zeros((n_points, 3))
    y_stream = np.zeros((n_points, 2))
    shift_weight = np.zeros(n_points)

    for i in range(n_points):
        x_stream[i] = rng.normal(0.0, 1.0, size=3)
        if i < triangle_steps:
            weight = 0.0
        elif i < triangle_steps + transition_steps:
            weight = (i - triangle_steps) / transition_steps
        else:
            weight = 1.0

        if rng.random() < weight:
            y_stream[i] = sample_point_in_square(rng=rng)
        else:
            y_stream[i] = sample_point_in_equilateral_triangle(rng=rng)

        shift_weight[i] = weight

    return (
        x_stream,
        y_stream,
        shift_weight,
        triangle_steps,
        transition_steps,
        square_steps,
    )


def test_adapt_nc_shape_shift_plot(monkeypatch):
    class SmallSampleMonteCarloHDR(online_adapt_nc.MonteCarloHDR):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, sample_size=100, **kwargs)

    monkeypatch.setattr(online_adapt_nc, "MonteCarloHDR", SmallSampleMonteCarloHDR)

    n_points = 60
    transition_steps = 20
    x_stream, y_stream, _, _, _, _ = generate_shape_shift_stream(
        n_points=n_points, transition_steps=transition_steps, seed=7
    )

    k_calibration = 50
    calibration_rng = np.random.default_rng(123)
    calibration_y = np.stack(
        [
            sample_point_in_equilateral_triangle(rng=calibration_rng)
            for _ in range(k_calibration)
        ]
    )
    calibration_data = [
        (calibration_rng.normal(0.0, 1.0, size=3), y) for y in calibration_y
    ]

    adapt_nc = online_adapt_nc.AdaptNC(
        delta=0.9,
        gamma_candidates=[0.002, 0.004, 0.008, 0.016],
        window_size=20,
        initial_threshold=None,
        calibration_data=calibration_data,
    )

    for x, y in zip(x_stream, y_stream):
        adapt_nc.observe_next_point(x, y)

    fig, ax = plt.subplots(figsize=(6, 6))
    adapt_nc.plot(ax)
    ax.scatter(y_stream[:, 0], y_stream[:, 1], s=8, alpha=0.5)
    ax.set_aspect(1.0)
    plt.close(fig)

    coverage_rate = adapt_nc.get_coverage_rate()
    assert 0.0 <= coverage_rate <= 1.0
    assert np.isfinite(adapt_nc.dtaci.current_threshold)
    assert len(adapt_nc.coverage_history) == n_points
