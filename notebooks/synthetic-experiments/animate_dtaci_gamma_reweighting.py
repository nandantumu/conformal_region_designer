"""Animate DtACI reweighting three ACI step-size experts.

The example uses a one-dimensional prediction problem with a changing residual
scale.  All controller updates are performed by the project's DtACI class.
"""

import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MATPLOTLIBRC = ROOT / "notebooks/case-studies/matplotlibrc"

import matplotlib

matplotlib.rc_file(MATPLOTLIBRC)
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.lines import Line2D

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from conformal_region_designer.online import DtACI

OUTPUT_DIR = Path(__file__).resolve().parent / "figures"
MP4_PATH = OUTPUT_DIR / "dtaci_gamma_reweighting.mp4"
POSTER_PATH = OUTPUT_DIR / "dtaci_gamma_reweighting_poster.png"

SEED = 17
DELTA = 0.90
WINDOW_SIZE = 50
GAMMAS = np.array([0.002, 0.02, 0.2])
GAMMA_NAMES = ("Low γ (slow)", "Medium γ", "High γ (fast)")
COLORS = ("#2563EB", "#F59E0B", "#D946EF")
N_STEPS = 400
FPS = 30
POINT_PREDICTION = 0.0
ERROR_WINDOW = 20


@dataclass(frozen=True)
class Trace:
    prediction: np.ndarray
    observation: np.ndarray
    observation_std: np.ndarray
    score: np.ndarray
    rolling_rmse: np.ndarray
    threshold: np.ndarray
    beta: np.ndarray
    losses: np.ndarray
    expert_alpha: np.ndarray
    weights: np.ndarray
    regime: tuple[str, ...]


def residual_scale(t: int) -> tuple[float, str]:
    if t < 100:
        return 0.12, "Baseline observational noise (σ = 0.12)"
    if t < 200:
        return 0.32, "Higher observational noise (σ = 0.32)"
    if t < 300:
        return 0.08, "Lower observational noise (σ = 0.08)"
    return 0.24, "Higher observational noise returns (σ = 0.24)"


def build_trace() -> Trace:
    rng = np.random.default_rng(SEED)
    calibration_scores = np.abs(rng.normal(0.0, 0.12, size=80))
    initial_threshold = float(
        np.quantile(calibration_scores, DELTA, method="higher")
    )

    controller = DtACI(
        score_fn=lambda x, z: abs(float(z[0] - x[0])),
        delta=DELTA,
        gamma_candidates=GAMMAS,
        window_size=WINDOW_SIZE,
        initial_threshold=initial_threshold,
    )
    # Begin the illustration immediately after calibration. The finite score
    # history makes the first online rank and quantile visually meaningful.
    controller.score_history = calibration_scores.tolist()

    prediction = np.empty(N_STEPS)
    observation = np.empty(N_STEPS)
    observation_std = np.empty(N_STEPS)
    score = np.empty(N_STEPS)
    threshold = np.empty(N_STEPS)
    beta = np.empty(N_STEPS)
    losses = np.empty((N_STEPS, len(GAMMAS)))
    expert_alpha = np.empty((N_STEPS + 1, len(GAMMAS)))
    weights = np.empty((N_STEPS + 1, len(GAMMAS)))
    regimes: list[str] = []

    expert_alpha[0] = controller.miscoverage_rate_t
    weights[0] = controller.normalized_expert_weights

    for t in range(N_STEPS):
        prediction[t] = POINT_PREDICTION
        scale, regime = residual_scale(t)
        observation_std[t] = scale
        regimes.append(regime)
        signed_residual = float(rng.normal(0.0, scale))
        observation[t] = prediction[t] + signed_residual
        score[t] = abs(signed_residual)

        x_t = np.array([prediction[t]])
        z_t = np.array([observation[t]])
        online_prediction = controller.prepare_prediction(x_t)
        threshold[t] = online_prediction.threshold
        alpha_before = controller.miscoverage_rate_t.copy()
        controller.update(x_t, z_t, online_prediction)

        beta[t] = controller.beta_history[-1]
        losses[t] = (1 - DELTA) * (beta[t] - alpha_before) - np.minimum(
            0.0, beta[t] - alpha_before
        )
        expert_alpha[t + 1] = controller.miscoverage_rate_t
        weights[t + 1] = controller.normalized_expert_weights

    rolling_rmse = np.empty(N_STEPS)
    for t in range(N_STEPS):
        start = max(0, t - ERROR_WINDOW + 1)
        rolling_rmse[t] = np.sqrt(np.mean(np.square(score[start : t + 1])))

    return Trace(
        prediction=prediction,
        observation=observation,
        observation_std=observation_std,
        score=score,
        rolling_rmse=rolling_rmse,
        threshold=threshold,
        beta=beta,
        losses=losses,
        expert_alpha=expert_alpha,
        weights=weights,
        regime=tuple(regimes),
    )


def make_animation(trace: Trace) -> None:
    figure = plt.figure(figsize=(12.8, 7.2), dpi=150, facecolor="white")
    grid = figure.add_gridspec(
        3,
        1,
        height_ratios=(1.35, 0.55, 1.0),
        left=0.065,
        right=0.975,
        bottom=0.105,
        top=0.90,
        hspace=0.24,
    )
    prediction_axis = figure.add_subplot(grid[0, 0])
    error_axis = figure.add_subplot(grid[1, 0], sharex=prediction_axis)
    weight_axis = figure.add_subplot(grid[2, 0], sharex=prediction_axis)

    subtitle = figure.text(
        0.065,
        0.955,
        "",
        ha="left",
        va="center",
        fontsize=13,
        color="#475569",
    )
    footer = figure.text(
        0.065,
        0.035,
        "Absolute errors and rolling RMSE show the realized error change; dashed σ shows the generating scale.",
        ha="left",
        va="center",
        fontsize=11.5,
        color="#475569",
    )

    prediction_axis.set_title("One-dimensional prediction stream", loc="left")
    prediction_axis.set_ylabel("Response")
    prediction_axis.set_xlim(0, N_STEPS)
    prediction_axis.tick_params(axis="x", labelbottom=False)
    prediction_axis.grid(axis="y", color="#CBD5E1", linewidth=0.7, alpha=0.65)
    prediction_axis.spines[["top", "right"]].set_visible(False)

    error_axis.set_ylabel("Error scale")
    error_axis.tick_params(axis="x", labelbottom=False)
    error_axis.set_ylim(
        0, 1.08 * max(np.max(trace.score), np.max(trace.observation_std))
    )
    error_axis.grid(axis="y", color="#CBD5E1", linewidth=0.7, alpha=0.65)
    error_axis.spines[["top", "right"]].set_visible(False)
    (error_points,) = error_axis.plot(
        [],
        [],
        color="#64748B",
        marker="o",
        markersize=2.8,
        linewidth=0,
        alpha=0.55,
        label="$|y_t-\\hat{y}_t|$",
        zorder=2,
    )
    (rolling_error_line,) = error_axis.plot(
        [],
        [],
        color="#0F766E",
        linewidth=2.8,
        label=f"{ERROR_WINDOW}-sample RMSE",
        zorder=4,
    )
    (scale_line,) = error_axis.plot(
        [],
        [],
        color="#94A3B8",
        linewidth=1.8,
        linestyle="--",
        drawstyle="steps-post",
        label="Generating $\\sigma_t$",
        zorder=3,
    )
    (rolling_error_point,) = error_axis.plot(
        [],
        [],
        marker="o",
        markersize=7,
        markeredgewidth=1.5,
        markeredgecolor="white",
        color="#0F766E",
        linestyle="none",
        zorder=5,
    )
    error_axis.legend(
        loc="upper left", ncol=3, frameon=False, fontsize=9.5, borderaxespad=0
    )

    (observed_line,) = prediction_axis.plot(
        [],
        [],
        color="#0F172A",
        marker="o",
        markersize=4.2,
        linewidth=0,
        label="Observation",
        zorder=4,
    )
    (prediction_line,) = prediction_axis.plot(
        [], [], color="#64748B", linewidth=2.0, label="Point prediction", zorder=3
    )
    (current_point,) = prediction_axis.plot(
        [],
        [],
        marker="o",
        markersize=10,
        markeredgewidth=2.2,
        markeredgecolor="white",
        color="#DC2626",
        linestyle="none",
        zorder=7,
    )
    interval_artists: list = []
    prediction_axis.legend(
        handles=(
            Line2D([0], [0], color="#64748B", linewidth=2.0, label="Point prediction"),
            Line2D(
                [0],
                [0],
                color="#0F172A",
                marker="o",
                markersize=4,
                linewidth=0,
                label="Observation",
            ),
            Line2D(
                [0],
                [0],
                color="#93C5FD",
                linewidth=8,
                alpha=0.65,
                label="DtACI interval",
            ),
        ),
        loc="upper left",
        ncol=3,
        frameon=False,
        fontsize=10.5,
        borderaxespad=0,
    )

    weight_axis.set_title("Weight redistribution over time", loc="left")
    weight_axis.set_ylim(0, min(1.0, max(0.78, 1.08 * np.max(trace.weights))))
    weight_axis.set_xlabel("Online round")
    weight_axis.set_ylabel("Expert weight")
    weight_axis.grid(color="#CBD5E1", linewidth=0.7, alpha=0.65)
    weight_axis.spines[["top", "right"]].set_visible(False)
    weight_lines = [
        weight_axis.plot([], [], color=color, linewidth=3.0, label=name)[0]
        for color, name in zip(COLORS, GAMMA_NAMES)
    ]
    current_round_line = weight_axis.axvline(
        0, color="#0F172A", linewidth=1.2, linestyle="--", alpha=0.75
    )
    prediction_round_line = prediction_axis.axvline(
        0, color="#0F172A", linewidth=1.2, linestyle="--", alpha=0.75
    )
    error_round_line = error_axis.axvline(
        0, color="#0F172A", linewidth=1.2, linestyle="--", alpha=0.75
    )
    weight_axis.legend(loc="upper left", ncol=3, frameon=False, fontsize=10.5)

    finite_bounds = np.concatenate(
        (
            trace.prediction - trace.threshold,
            trace.prediction + trace.threshold,
            trace.observation,
        )
    )
    y_min, y_max = np.nanmin(finite_bounds), np.nanmax(finite_bounds)
    y_pad = 0.09 * (y_max - y_min)
    prediction_axis.set_ylim(y_min - y_pad, y_max + y_pad)

    def draw_frame(state: int):
        nonlocal interval_artists
        for artist in interval_artists:
            artist.remove()
        interval_artists = []

        if state == 0:
            subtitle.set_text(
                "Calibrated start  •  90% target coverage  •  all three experts begin equally weighted"
            )
            observed_line.set_data([], [])
            prediction_line.set_data([], [])
            current_point.set_data([], [])
            error_points.set_data([], [])
            rolling_error_line.set_data([], [])
            scale_line.set_data([], [])
            rolling_error_point.set_data([], [])
            current_round_line.set_xdata([0, 0])
            prediction_round_line.set_xdata([0, 0])
            error_round_line.set_xdata([0, 0])
        else:
            current = state - 1
            shown = np.arange(1, state + 1)
            prediction_line.set_data(shown, trace.prediction[:state])
            observed_line.set_data(shown, trace.observation[:state])
            current_point.set_data([state], [trace.observation[current]])
            error_points.set_data(shown, trace.score[:state])
            rolling_error_line.set_data(shown, trace.rolling_rmse[:state])
            scale_line.set_data(shown, trace.observation_std[:state])
            rolling_error_point.set_data([state], [trace.rolling_rmse[current]])
            lower = trace.prediction[:state] - trace.threshold[:state]
            upper = trace.prediction[:state] + trace.threshold[:state]
            band = prediction_axis.fill_between(
                shown, lower, upper, color="#93C5FD", alpha=0.38, linewidth=0, zorder=1
            )
            (lower_line,) = prediction_axis.plot(
                shown, lower, color="#3B82F6", linewidth=0.9, alpha=0.85, zorder=2
            )
            (upper_line,) = prediction_axis.plot(
                shown, upper, color="#3B82F6", linewidth=0.9, alpha=0.85, zorder=2
            )
            interval_artists.extend((band, lower_line, upper_line))
            hit = trace.score[current] <= trace.threshold[current]
            current_point.set_color("#16A34A" if hit else "#DC2626")
            subtitle.set_text(
                f"Round {state:03d}  •  {trace.regime[current]}  •  "
                f"residual rank $\\beta_t$ = {trace.beta[current]:.2f}  •  "
                f"{'covered' if hit else 'missed'}"
            )
            current_round_line.set_xdata([state, state])
            prediction_round_line.set_xdata([state, state])
            error_round_line.set_xdata([state, state])

        history_rounds = np.arange(state + 1)
        for row, line in enumerate(weight_lines):
            line.set_data(history_rounds, trace.weights[: state + 1, row])

        return (
            subtitle,
            footer,
            observed_line,
            prediction_line,
            current_point,
            current_round_line,
            prediction_round_line,
            error_round_line,
            error_points,
            rolling_error_line,
            scale_line,
            rolling_error_point,
            *weight_lines,
            *interval_artists,
        )

    frames = [0] * 30 + list(range(2, N_STEPS + 1, 2)) + [N_STEPS] * 45
    movie = animation.FuncAnimation(
        figure,
        draw_frame,
        frames=frames,
        interval=1000 / FPS,
        blit=False,
        repeat=False,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    writer = animation.FFMpegWriter(
        fps=FPS,
        codec="libx264",
        bitrate=4500,
        metadata={
            "title": "DtACI gamma reweighting",
            "artist": "adaptive_non_conformity_scores",
        },
        extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    )
    movie.save(MP4_PATH, writer=writer, dpi=150)
    draw_frame(N_STEPS)
    figure.savefig(POSTER_PATH, dpi=150, facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    make_animation(build_trace())
