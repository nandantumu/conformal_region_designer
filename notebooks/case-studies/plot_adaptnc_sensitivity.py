"""Plot heatmaps from one or more AdaptNC sensitivity summaries."""

import argparse
import json

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_METRICS = (
    "final_coverage_mean",
    "mean_local_coverage_mean",
    "mean_finite_volume_mean",
    "runtime_mean",
)
METRIC_LABELS = {
    "final_coverage_mean": "Final coverage",
    "absolute_coverage_error_mean": "Absolute coverage error",
    "mean_local_coverage_mean": "Mean local coverage",
    "minimum_local_coverage_mean": "Minimum local coverage",
    "mean_finite_volume_mean": "Mean finite volume",
    "median_finite_volume_mean": "Median finite volume",
    "vacuous_fraction_mean": "Vacuous fraction",
    "runtime_mean": "Runtime (s)",
    "step_mean_ms_mean": "Step time (ms)",
    "mean_score_weight_effective_sample_size_mean": "Mean score-weight ESS",
}


def load_metric_grid(summary: dict, metric: str) -> np.ndarray:
    """Return a window-size by update-period metric matrix."""
    window_sizes = summary["window_sizes"]
    update_periods = summary["update_periods"]
    return np.asarray(
        [
            [
                summary["grid"][f"window_{window_size}__ts_{update_period}"][metric]
                for update_period in update_periods
            ]
            for window_size in window_sizes
        ],
        dtype=float,
    )


def plot_summary(summary: dict, metrics, title: str):
    """Create a compact heatmap panel for one environment."""
    figure, axes = plt.subplots(
        1,
        len(metrics),
        figsize=(4.2 * len(metrics), 4.2),
        constrained_layout=True,
        squeeze=False,
    )
    axes = axes[0]
    window_sizes = summary["window_sizes"]
    update_periods = summary["update_periods"]
    for axis, metric in zip(axes, metrics):
        values = load_metric_grid(summary, metric)
        image = axis.imshow(values, aspect="auto", origin="lower")
        axis.set_xticks(range(len(update_periods)), update_periods, rotation=45)
        axis.set_yticks(range(len(window_sizes)), window_sizes)
        axis.set_xlabel(r"Score update period $t_s$")
        axis.set_ylabel("Window size")
        axis.set_title(METRIC_LABELS.get(metric, metric))
        finite_values = values[np.isfinite(values)]
        midpoint = float(np.mean(finite_values)) if finite_values.size else 0.0
        for row in range(values.shape[0]):
            for column in range(values.shape[1]):
                value = values[row, column]
                label = "nan" if not np.isfinite(value) else f"{value:.3g}"
                axis.text(
                    column,
                    row,
                    label,
                    ha="center",
                    va="center",
                    color="white"
                    if np.isfinite(value) and value > midpoint
                    else "black",
                    fontsize=7,
                )
        figure.colorbar(image, ax=axis, shrink=0.8)
    figure.suptitle(title)
    return figure


def main():
    parser = argparse.ArgumentParser(
        description="Plot AdaptNC window-size/update-period sensitivity heatmaps"
    )
    parser.add_argument("summaries", nargs="+", type=Path)
    parser.add_argument("--metrics", nargs="+", default=DEFAULT_METRICS)
    parser.add_argument("--output-dir", type=Path, default=Path("sensitivity_plots"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for summary_path in args.summaries:
        with open(summary_path) as file:
            summary = json.load(file)
        missing = [
            metric
            for metric in args.metrics
            if any(metric not in entry for entry in summary.get("grid", {}).values())
        ]
        if missing:
            raise ValueError(
                f"{summary_path} does not contain requested metrics: {missing}"
            )
        environment = summary_path.parent.name
        figure = plot_summary(summary, args.metrics, environment.replace("_", " "))
        output = args.output_dir / f"{environment}_sensitivity.png"
        figure.savefig(output, dpi=200, bbox_inches="tight")
        plt.close(figure)
        print(f"Saved {output}")


if __name__ == "__main__":
    main()
