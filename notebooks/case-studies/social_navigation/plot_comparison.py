"""
Load and visualize comparison results from run_comparison.py
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
import argparse

from conformal_region_designer.utils.metrics import sliding_window_coverage
from conformal_region_designer.utils.comparison import (
    ACI_SUMMARY_PREFIXES,
    load_aci_sweep,
    plot_aci_dtaci_comparison,
)


def load_results(results_dir):
    """Load all results from the comparison run."""
    results_dir = Path(results_dir)

    def load_json(path):
        with open(path, "r") as f:
            return json.load(f)

    def convert_arrays(d, keys):
        converted = dict(d)
        for k in keys:
            if k in converted:
                arr = np.array(converted[k])
                converted[k] = float(arr) if arr.shape == () else arr
        return converted

    # Load simulation data
    sim_raw = load_json(results_dir / "simulation_data.json")
    sim_data = convert_arrays(
        sim_raw,
        keys=["residuals", "radii", "positions"],
    )

    # Load algorithm results
    adaptnc = convert_arrays(
        load_json(results_dir / "adaptnc_results.json"),
        keys=["thresholds", "coverage", "volumes", "expert_weights", "covered"],
    )
    adaptnc_noreplay = convert_arrays(
        load_json(results_dir / "adaptnc_noreplay_results.json"),
        keys=["thresholds", "coverage", "volumes", "expert_weights", "covered"],
    )
    adaptnc_uniform = convert_arrays(
        load_json(results_dir / "adaptnc_uniform_results.json"),
        keys=["thresholds", "coverage", "volumes", "expert_weights", "covered"],
    )
    dtaci = convert_arrays(
        load_json(results_dir / "dtaci_results.json"),
        keys=["thresholds", "coverage", "volumes", "expert_weights", "covered"],
    )
    sfogd = convert_arrays(
        load_json(results_dir / "sfogd_results.json"),
        keys=["thresholds", "prediction_thresholds", "coverage", "volumes", "covered"],
    )
    saocp = convert_arrays(
        load_json(results_dir / "saocp_results.json"),
        keys=[
            "thresholds",
            "prediction_thresholds",
            "coverage",
            "volumes",
            "covered",
            "active_expert_counts",
        ],
    )
    splitcp = convert_arrays(
        load_json(results_dir / "splitcp_results.json"),
        keys=["threshold", "thresholds", "coverage", "volumes", "covered"],
    )
    shapecp = convert_arrays(
        load_json(results_dir / "shapecp_results.json"),
        keys=["threshold", "thresholds", "coverage", "volumes", "covered"],
    )

    # Load summary
    summary = load_json(results_dir / "summary.json")

    return {
        "simulation": sim_data,
        "adaptnc": adaptnc,
        "adaptnc_noreplay": adaptnc_noreplay,
        "adaptnc_uniform": adaptnc_uniform,
        "aci_experts": load_aci_sweep(results_dir / "aci_experts_results.json"),
        "dtaci": dtaci,
        "sfogd": sfogd,
        "saocp": saocp,
        "splitcp": splitcp,
        "shapecp": shapecp,
        "summary": summary,
    }


def plot_coverage_comparison(results, output_path=None):
    """Plot coverage comparison across all three methods."""
    fig, ax = plt.subplots(figsize=(12, 5))

    T = len(results["adaptnc"]["coverage"])
    time = np.arange(T)
    delta = results["summary"]["delta"]

    ax.plot(
        time, results["adaptnc"]["coverage"], label="AdaptNC", linewidth=2, alpha=0.8
    )
    ax.plot(
        time,
        results["adaptnc_noreplay"]["coverage"],
        label="AdaptNC (no replay)",
        linewidth=2,
        alpha=0.8,
        linestyle="--",
    )
    ax.plot(
        time,
        results["adaptnc_uniform"]["coverage"],
        label="AdaptNC (Uniform Window)",
        linewidth=2,
        color="#17becf",
        linestyle=(0, (3, 1, 1, 1)),
    )
    ax.plot(time, results["dtaci"]["coverage"], label="DtACI", linewidth=2, alpha=0.8)
    ax.plot(
        time,
        results["sfogd"]["coverage"],
        label="SF-OGD",
        linewidth=2,
        color="#9467bd",
        linestyle=":",
    )
    ax.plot(
        time,
        results["saocp"]["coverage"],
        label="SAOCP",
        linewidth=2,
        color="#8c564b",
        linestyle="-.",
    )
    ax.plot(
        time, results["splitcp"]["coverage"], label="Split-CP", linewidth=2, alpha=0.8
    )
    ax.plot(
        time, results["shapecp"]["coverage"], label="Shape-CP", linewidth=2, alpha=0.8
    )

    ax.axhline(
        delta,
        color="red",
        linestyle="--",
        alpha=0.7,
        label=f"Target (δ={delta:.1%})",
    )

    ax.set_xlabel("Timestep", fontsize=12)
    ax.set_ylabel("Cumulative Coverage", fontsize=12)
    ax.set_title(
        "Coverage Comparison: AdaptNC variants vs DtACI vs Split-CP", fontsize=14
    )
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=11)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Saved: {output_path}")

    plt.show()


def plot_local_coverage_comparison(results, window=100, output_path=None):
    """Plot centered sliding-window coverage for each method."""

    fig, ax = plt.subplots(figsize=(12, 5))

    time = np.arange(len(results["adaptnc"]["covered"]))
    window = min(window, len(time))
    delta = results["summary"]["delta"]

    adaptnc_local = sliding_window_coverage(
        results["adaptnc"]["covered"], window=window
    )
    adaptnc_nr_local = sliding_window_coverage(
        results["adaptnc_noreplay"]["covered"], window=window
    )
    adaptnc_uniform_local = sliding_window_coverage(
        results["adaptnc_uniform"]["covered"], window=window
    )
    dtaci_local = sliding_window_coverage(results["dtaci"]["covered"], window=window)
    sfogd_local = sliding_window_coverage(results["sfogd"]["covered"], window=window)
    saocp_local = sliding_window_coverage(results["saocp"]["covered"], window=window)
    splitcp_local = sliding_window_coverage(
        results["splitcp"]["covered"], window=window
    )
    shapecp_local = sliding_window_coverage(
        results["shapecp"]["covered"], window=window
    )

    ax.plot(time, adaptnc_local, label="AdaptNC (local)", linewidth=2, alpha=0.8)
    ax.plot(
        time,
        adaptnc_nr_local,
        label="AdaptNC (no replay, local)",
        linewidth=2,
        alpha=0.8,
        linestyle="--",
    )
    ax.plot(
        time,
        adaptnc_uniform_local,
        label="AdaptNC (Uniform Window, local)",
        linewidth=2,
        color="#17becf",
        linestyle=(0, (3, 1, 1, 1)),
    )
    ax.plot(time, dtaci_local, label="DtACI (local)", linewidth=2, alpha=0.8)
    ax.plot(
        time,
        sfogd_local,
        label="SF-OGD (local)",
        linewidth=2,
        color="#9467bd",
        linestyle=":",
    )
    ax.plot(
        time,
        saocp_local,
        label="SAOCP (local)",
        linewidth=2,
        color="#8c564b",
        linestyle="-.",
    )
    ax.plot(time, splitcp_local, label="Split-CP (local)", linewidth=2, alpha=0.8)
    ax.plot(time, shapecp_local, label="Shape-CP (local)", linewidth=2, alpha=0.8)

    ax.axhline(
        delta,
        color="red",
        linestyle="--",
        alpha=0.7,
        label=f"Target (δ={delta:.1%})",
    )

    ax.set_xlabel("Timestep", fontsize=12)
    ax.set_ylabel(f"Local Coverage (window={window})", fontsize=12)
    ax.set_title(
        f"Local Coverage (centered window={window}): AdaptNC variants vs DtACI vs Split-CP",
        fontsize=14,
    )
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=11)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Saved: {output_path}")

    plt.show()


def plot_threshold_comparison(results, output_path=None):
    """Plot threshold evolution comparison."""
    fig, ax = plt.subplots(figsize=(12, 5))

    T = len(results["adaptnc"]["thresholds"])
    time = np.arange(T)

    ax.plot(
        time, results["adaptnc"]["thresholds"], label="AdaptNC", linewidth=2, alpha=0.8
    )
    ax.plot(
        time,
        results["adaptnc_noreplay"]["thresholds"],
        label="AdaptNC (no replay)",
        linewidth=2,
        alpha=0.8,
        linestyle="--",
    )
    ax.plot(
        time,
        results["adaptnc_uniform"]["thresholds"],
        label="AdaptNC (Uniform Window)",
        linewidth=2,
        color="#17becf",
        linestyle=(0, (3, 1, 1, 1)),
    )
    ax.plot(time, results["dtaci"]["thresholds"], label="DtACI", linewidth=2, alpha=0.8)
    ax.plot(
        time,
        results["sfogd"]["thresholds"],
        label="SF-OGD",
        linewidth=2,
        color="#9467bd",
        linestyle=":",
    )
    ax.plot(
        time,
        results["saocp"]["thresholds"],
        label="SAOCP",
        linewidth=2,
        color="#8c564b",
        linestyle="-.",
    )
    ax.axhline(
        results["splitcp"]["threshold"],
        color="tab:green",
        linestyle="--",
        linewidth=2,
        alpha=0.8,
        label="Split-CP (fixed)",
    )
    ax.axhline(
        results["shapecp"]["threshold"],
        color="tab:pink",
        linestyle="--",
        linewidth=2,
        alpha=0.8,
        label="Shape-CP (fixed score)",
    )

    ax.set_xlabel("Timestep", fontsize=12)
    ax.set_ylabel("Post-update threshold", fontsize=12)
    ax.set_title("Threshold Evolution Comparison", fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=11)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Saved: {output_path}")

    plt.show()


def plot_volume_comparison(results, output_path=None):
    """Plot AdaptNC volume evolution with and without replay."""
    fig, ax = plt.subplots(figsize=(12, 5))

    vol = results["adaptnc"]["volumes"].copy()
    vol_nr = results["adaptnc_noreplay"]["volumes"].copy()
    vol_uniform = results["adaptnc_uniform"]["volumes"].copy()
    vol_dt = results["dtaci"]["volumes"].copy()
    vol_sf = results["sfogd"]["volumes"].copy()
    vol_sa = results["saocp"]["volumes"].copy()
    vol_shape = results["shapecp"]["volumes"].copy()

    inf_mask = np.isinf(vol)
    inf_mask_nr = np.isinf(vol_nr)
    inf_mask_uniform = np.isinf(vol_uniform)
    inf_mask_dt = np.isinf(vol_dt)
    inf_mask_sf = np.isinf(vol_sf)
    inf_mask_sa = np.isinf(vol_sa)
    inf_mask_shape = np.isinf(vol_shape)
    vol[inf_mask] = np.nan
    vol_nr[inf_mask_nr] = np.nan
    vol_uniform[inf_mask_uniform] = np.nan
    vol_dt[inf_mask_dt] = np.nan
    vol_sf[inf_mask_sf] = np.nan
    vol_sa[inf_mask_sa] = np.nan
    vol_shape[inf_mask_shape] = np.nan

    time = np.arange(len(vol))

    ax.plot(
        time,
        vol,
        linewidth=2,
        alpha=0.8,
        color="tab:purple",
        label=f"AdaptNC (inf: {np.sum(inf_mask)})",
    )
    ax.plot(
        time,
        vol_nr,
        linewidth=2,
        alpha=0.8,
        color="tab:orange",
        linestyle="--",
        label=f"AdaptNC (no replay, inf: {np.sum(inf_mask_nr)})",
    )
    ax.plot(
        time,
        vol_uniform,
        linewidth=2,
        color="#17becf",
        linestyle=(0, (3, 1, 1, 1)),
        label=f"AdaptNC (Uniform Window, inf: {np.sum(inf_mask_uniform)})",
    )
    ax.plot(
        time,
        vol_dt,
        linewidth=2,
        alpha=0.8,
        color="tab:green",
        linestyle="-.",
        label=f"DtACI (inf: {np.sum(inf_mask_dt)})",
    )
    ax.plot(
        time,
        vol_sf,
        linewidth=2,
        color="#9467bd",
        linestyle=":",
        label=f"SF-OGD (inf: {np.sum(inf_mask_sf)})",
    )
    ax.plot(
        time,
        vol_sa,
        linewidth=2,
        color="#8c564b",
        linestyle="-.",
        label=f"SAOCP (inf: {np.sum(inf_mask_sa)})",
    )
    ax.plot(
        time,
        vol_shape,
        linewidth=2,
        color="tab:pink",
        linestyle="--",
        label=f"Shape-CP (inf: {np.sum(inf_mask_shape)})",
    )
    ax.set_xlabel("Timestep", fontsize=12)
    ax.set_ylabel("Post-update volume", fontsize=12)
    ax.set_title(
        f"Region Volume (inf AdaptNC: {np.sum(inf_mask)}, no-replay: {np.sum(inf_mask_nr)}, DtACI: {np.sum(inf_mask_dt)})",
        fontsize=14,
    )
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Saved: {output_path}")

    plt.show()


def plot_expert_weights_comparison(results, output_path=None):
    """Plot expert weights evolution for AdaptNC variants and DtACI."""
    fig, axes = plt.subplots(1, 3, figsize=(20, 5))

    T = len(results["adaptnc"]["expert_weights"])
    time = np.arange(T)

    # Get gamma candidates from summary (or hardcode known values)
    gamma_candidates = [
        0.002,
        0.004,
        0.008,
        0.016,
        0.032,
        0.064,
        0.128,
        0.256,
        0.512,
        1.024,
    ]
    labels = [f"γ={g:.3f}" for g in gamma_candidates]

    # AdaptNC weights
    for i in range(results["adaptnc"]["expert_weights"].shape[1]):
        axes[0].plot(
            time,
            results["adaptnc"]["expert_weights"][:, i],
            label=labels[i],
            linewidth=1.2,
            alpha=0.8,
        )
    axes[0].set_xlabel("Timestep", fontsize=12)
    axes[0].set_ylabel("Weight", fontsize=12)
    axes[0].set_title("AdaptNC Expert Weights Evolution", fontsize=14)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=9)

    # AdaptNC no-replay weights
    for i in range(results["adaptnc_noreplay"]["expert_weights"].shape[1]):
        axes[1].plot(
            time,
            results["adaptnc_noreplay"]["expert_weights"][:, i],
            label=labels[i],
            linewidth=1.2,
            alpha=0.8,
        )
    axes[1].set_xlabel("Timestep", fontsize=12)
    axes[1].set_ylabel("Weight", fontsize=12)
    axes[1].set_title("AdaptNC (no replay) Expert Weights", fontsize=14)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=9)

    # DtACI weights
    for i in range(results["dtaci"]["expert_weights"].shape[1]):
        axes[2].plot(
            time,
            results["dtaci"]["expert_weights"][:, i],
            label=labels[i],
            linewidth=1.2,
            alpha=0.8,
        )
    axes[2].set_xlabel("Timestep", fontsize=12)
    axes[2].set_ylabel("Weight", fontsize=12)
    axes[2].set_title("DtACI Expert Weights Evolution", fontsize=14)
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=9)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Saved: {output_path}")

    plt.show()


def plot_runtime_comparison(results, output_path=None):
    labels = [
        "AdaptNC",
        "AdaptNC\n(no replay)",
        "AdaptNC\n(Uniform Window)",
        "DtACI",
        "SF-OGD",
        "SAOCP",
        "Split-CP",
        "Shape-CP",
    ]
    keys = [
        "adaptnc_runtime",
        "adaptnc_noreplay_runtime",
        "adaptnc_uniform_runtime",
        "dtaci_runtime",
        "sfogd_runtime",
        "saocp_runtime",
        "splitcp_runtime",
        "shapecp_runtime",
    ]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(labels, [results["summary"][key] for key in keys])
    ax.set_ylabel("Runtime (seconds)")
    ax.set_title("Runtime Comparison")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Saved: {output_path}")
    plt.show()


def plot_residuals_with_radius(results, output_path=None):
    """Plot residuals colored by cooperation radius."""
    fig, ax = plt.subplots(figsize=(8, 7))

    residuals = results["simulation"]["residuals"]
    radii = results["simulation"]["radii"]

    sc = ax.scatter(
        residuals[:, 0],
        residuals[:, 1],
        c=radii,
        cmap="viridis",
        s=10,
        alpha=0.6,
    )

    ax.axhline(0, color="gray", linestyle="--", alpha=0.4)
    ax.axvline(0, color="gray", linestyle="--", alpha=0.4)
    ax.set_xlabel("X residual (pred - true)", fontsize=12)
    ax.set_ylabel("Y residual (pred - true)", fontsize=12)
    ax.set_title("Prediction Residuals (colored by cooperation radius)", fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal")

    fig.colorbar(sc, ax=ax, label="Cooperation radius [m]")

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Saved: {output_path}")

    plt.show()


def print_summary(results):
    """Print summary statistics."""
    summary = results["summary"]

    print("=" * 80)
    print("COMPARISON SUMMARY")
    print("=" * 80)
    print("\nParameters:")
    print(f"  Target coverage (δ): {summary['delta']}")
    print(f"  Timesteps (T): {summary['T']}")
    print(f"  Calibration size: {summary['k_calibration']}")
    print(f"  Random seed: {summary['seed']}")

    print("\nFinal Coverage:")
    print(
        f"  AdaptNC:  {summary['adaptnc_final_coverage']:.4f} ({summary['adaptnc_final_coverage']:.2%})"
    )
    print(
        f"  AdaptNC (no replay): {summary['adaptnc_noreplay_final_coverage']:.4f} ({summary['adaptnc_noreplay_final_coverage']:.2%})"
    )
    print(
        f"  AdaptNC (Uniform Window): {summary['adaptnc_uniform_final_coverage']:.4f} "
        f"({summary['adaptnc_uniform_final_coverage']:.2%})"
    )
    print(
        f"  DtACI:    {summary['dtaci_final_coverage']:.4f} ({summary['dtaci_final_coverage']:.2%})"
    )
    print(
        f"  SF-OGD:   {summary['sfogd_final_coverage']:.4f} ({summary['sfogd_final_coverage']:.2%})"
    )
    print(
        f"  SAOCP:    {summary['saocp_final_coverage']:.4f} ({summary['saocp_final_coverage']:.2%})"
    )
    print(
        f"  Split-CP: {summary['splitcp_final_coverage']:.4f} ({summary['splitcp_final_coverage']:.2%})"
    )
    for gamma, prefix in ACI_SUMMARY_PREFIXES.items():
        value = summary[f"{prefix}_final_coverage"]
        print(f"  ACI (gamma={gamma}): {value:.4f} ({value:.2%})")
    print(f"  Target:   {summary['delta']:.4f} ({(summary['delta']):.2%})")

    print("\nFinal/Fixed Thresholds:")
    print(f"  AdaptNC:  {summary['adaptnc_final_threshold']:.6f}")
    print(f"  AdaptNC (no replay): {summary['adaptnc_noreplay_final_threshold']:.6f}")
    print(
        f"  AdaptNC (Uniform Window): {summary['adaptnc_uniform_final_threshold']:.6f}"
    )
    print(f"  DtACI:    {summary['dtaci_final_threshold']:.6f}")
    print(f"  SF-OGD:   {summary['sfogd_final_threshold']:.6f}")
    print(f"  SAOCP:    {summary['saocp_final_threshold']:.6f}")
    print(f"  Split-CP: {summary['splitcp_threshold']:.6f}")

    print("\nAdaptNC Region Volume (mean, excluding inf):")
    print(f"  AdaptNC:            {summary['adaptnc_mean_volume']:.6f}")
    print(f"  AdaptNC (no replay): {summary['adaptnc_noreplay_mean_volume']:.6f}")

    # Compute additional statistics
    adaptnc_coverage = results["adaptnc"]["coverage"]
    adaptnc_nr_coverage = results["adaptnc_noreplay"]["coverage"]
    dtaci_coverage = results["dtaci"]["coverage"]
    sfogd_coverage = results["sfogd"]["coverage"]
    saocp_coverage = results["saocp"]["coverage"]
    splitcp_coverage = results["splitcp"]["coverage"]

    target = summary["delta"]

    print("\nCoverage Deviation from Target:")
    print(f"  AdaptNC:  {adaptnc_coverage[-1] - target:+.4f}")
    print(f"  AdaptNC (no replay): {adaptnc_nr_coverage[-1] - target:+.4f}")
    print(f"  DtACI:    {dtaci_coverage[-1] - target:+.4f}")
    print(f"  SF-OGD:   {sfogd_coverage[-1] - target:+.4f}")
    print(f"  SAOCP:    {saocp_coverage[-1] - target:+.4f}")
    print(f"  Split-CP: {splitcp_coverage[-1] - target:+.4f}")

    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="Plot comparison results")
    parser.add_argument(
        "--results-dir",
        type=str,
        default="comparison_results",
        help="Directory containing comparison results",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to save plots (if None, only display)",
    )

    args = parser.parse_args()

    # Load results
    print(f"Loading results from: {args.results_dir}")
    results = load_results(args.results_dir)

    # Print summary
    print_summary(results)

    # Prepare output paths if specified
    if args.output_dir:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(exist_ok=True, parents=True)
        print(f"\nSaving plots to: {output_dir}")
    else:
        output_dir = None

    # Generate all plots
    print("\nGenerating plots...")

    plot_coverage_comparison(
        results,
        output_path=output_dir / "coverage_comparison.png" if output_dir else None,
    )

    plot_local_coverage_comparison(
        results,
        window=100,
        output_path=output_dir / "local_coverage_comparison.png"
        if output_dir
        else None,
    )

    plot_threshold_comparison(
        results,
        output_path=output_dir / "threshold_comparison.png" if output_dir else None,
    )

    plot_volume_comparison(
        results,
        output_path=output_dir / "adaptnc_volume.png" if output_dir else None,
    )

    plot_expert_weights_comparison(
        results,
        output_path=output_dir / "expert_weights_comparison.png"
        if output_dir
        else None,
    )

    plot_runtime_comparison(
        results,
        output_path=output_dir / "runtime_comparison.png" if output_dir else None,
    )

    plot_aci_dtaci_comparison(
        results["dtaci"],
        results["aci_experts"],
        output_dir / "aci_dtaci_comparison.png" if output_dir else None,
    )
    plt.show()

    plot_residuals_with_radius(
        results,
        output_path=output_dir / "residuals_scatter.png" if output_dir else None,
    )

    print("\nDone!")


if __name__ == "__main__":
    main()
