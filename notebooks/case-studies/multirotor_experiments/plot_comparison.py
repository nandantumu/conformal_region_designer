"""
Plot comparison results for multirotor run_comparison.py JSON outputs.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from conformal_region_designer.utils.metrics import sliding_window_coverage
from conformal_region_designer.utils.comparison import (
    load_aci_sweep,
    plot_aci_dtaci_comparison,
)


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def _to_arrays(d, keys):
    out = dict(d)
    for k in keys:
        if k in out:
            arr = np.array(out[k])
            out[k] = float(arr) if arr.shape == () else arr
    return out


def load_results(results_dir):
    p = Path(results_dir)
    sim = _to_arrays(load_json(p / "simulation_data.json"), ["residuals"])
    adaptnc = _to_arrays(
        load_json(p / "adaptnc_results.json"),
        ["thresholds", "coverage", "volumes", "expert_weights", "covered"],
    )
    adaptnc_nr = _to_arrays(
        load_json(p / "adaptnc_noreplay_results.json"),
        ["thresholds", "coverage", "volumes", "expert_weights", "covered"],
    )
    adaptnc_uniform = _to_arrays(
        load_json(p / "adaptnc_uniform_results.json"),
        ["thresholds", "coverage", "volumes", "expert_weights", "covered"],
    )
    dtaci = _to_arrays(
        load_json(p / "dtaci_results.json"),
        ["thresholds", "coverage", "volumes", "expert_weights", "covered"],
    )
    sfogd = _to_arrays(
        load_json(p / "sfogd_results.json"),
        ["thresholds", "prediction_thresholds", "coverage", "volumes", "covered"],
    )
    saocp = _to_arrays(
        load_json(p / "saocp_results.json"),
        [
            "thresholds",
            "prediction_thresholds",
            "coverage",
            "volumes",
            "covered",
            "active_expert_counts",
        ],
    )
    splitcp = _to_arrays(
        load_json(p / "splitcp_results.json"),
        ["threshold", "thresholds", "coverage", "volumes", "covered"],
    )
    shapecp = _to_arrays(
        load_json(p / "shapecp_results.json"),
        ["threshold", "thresholds", "coverage", "volumes", "covered"],
    )
    summary = load_json(p / "summary.json")
    return {
        "simulation": sim,
        "adaptnc": adaptnc,
        "adaptnc_noreplay": adaptnc_nr,
        "adaptnc_uniform": adaptnc_uniform,
        "aci_experts": load_aci_sweep(p / "aci_experts_results.json"),
        "dtaci": dtaci,
        "sfogd": sfogd,
        "saocp": saocp,
        "splitcp": splitcp,
        "shapecp": shapecp,
        "summary": summary,
    }


def plot_coverage(results, output=None):
    T = len(results["adaptnc"]["coverage"])
    t = np.arange(T)
    delta = results["summary"]["delta"]

    plt.figure(figsize=(12, 5))
    plt.plot(t, results["adaptnc"]["coverage"], label="AdaptNC", lw=2)
    plt.plot(
        t,
        results["adaptnc_noreplay"]["coverage"],
        label="AdaptNC (no replay)",
        lw=2,
        ls="--",
    )
    plt.plot(
        t,
        results["adaptnc_uniform"]["coverage"],
        label="AdaptNC (Uniform Window)",
        lw=2,
        color="#17becf",
        ls=(0, (3, 1, 1, 1)),
    )
    plt.plot(t, results["dtaci"]["coverage"], label="DtACI", lw=2)
    plt.plot(
        t, results["sfogd"]["coverage"], label="SF-OGD", lw=2, color="#9467bd", ls=":"
    )
    plt.plot(
        t, results["saocp"]["coverage"], label="SAOCP", lw=2, color="#8c564b", ls="-."
    )
    plt.plot(t, results["splitcp"]["coverage"], label="Split-CP", lw=2)
    plt.plot(t, results["shapecp"]["coverage"], label="Shape-CP", lw=2)
    plt.axhline(delta, color="red", ls="--", label=f"Target δ={delta:.1%}")
    plt.ylim(0, 1)
    plt.xlabel("Timestep")
    plt.ylabel("Cumulative coverage")
    plt.title("Coverage comparison (multirotor)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    if output:
        plt.savefig(output, dpi=300, bbox_inches="tight")
        print(f"Saved: {output}")
    plt.show()


def plot_local_coverage(results, window=100, output=None):
    t = np.arange(len(results["adaptnc"]["covered"]))
    window = min(window, len(t))
    delta = results["summary"]["delta"]
    plt.figure(figsize=(12, 5))
    plt.plot(
        t,
        sliding_window_coverage(results["adaptnc"]["covered"], window),
        label="AdaptNC",
        lw=2,
    )
    plt.plot(
        t,
        sliding_window_coverage(results["adaptnc_noreplay"]["covered"], window),
        label="AdaptNC (no replay)",
        lw=2,
        ls="--",
    )
    plt.plot(
        t,
        sliding_window_coverage(results["adaptnc_uniform"]["covered"], window),
        label="AdaptNC (Uniform Window)",
        lw=2,
        color="#17becf",
        ls=(0, (3, 1, 1, 1)),
    )
    plt.plot(
        t,
        sliding_window_coverage(results["dtaci"]["covered"], window),
        label="DtACI",
        lw=2,
    )
    plt.plot(
        t,
        sliding_window_coverage(results["sfogd"]["covered"], window),
        label="SF-OGD",
        lw=2,
        color="#9467bd",
        ls=":",
    )
    plt.plot(
        t,
        sliding_window_coverage(results["saocp"]["covered"], window),
        label="SAOCP",
        lw=2,
        color="#8c564b",
        ls="-.",
    )
    plt.plot(
        t,
        sliding_window_coverage(results["splitcp"]["covered"], window),
        label="Split-CP",
        lw=2,
    )
    plt.plot(
        t,
        sliding_window_coverage(results["shapecp"]["covered"], window),
        label="Shape-CP",
        lw=2,
    )
    plt.axhline(delta, color="red", ls="--", label=f"Target δ={delta:.1%}")
    plt.ylim(0, 1)
    plt.xlabel("Timestep")
    plt.ylabel(f"Local coverage (window={window})")
    plt.title("Local coverage (multirotor)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    if output:
        plt.savefig(output, dpi=300, bbox_inches="tight")
        print(f"Saved: {output}")
    plt.show()


def plot_thresholds(results, output=None):
    t = np.arange(len(results["adaptnc"]["thresholds"]))
    plt.figure(figsize=(12, 5))
    plt.plot(t, results["adaptnc"]["thresholds"], label="AdaptNC", lw=2)
    plt.plot(
        t,
        results["adaptnc_noreplay"]["thresholds"],
        label="AdaptNC (no replay)",
        lw=2,
        ls="--",
    )
    plt.plot(
        t,
        results["adaptnc_uniform"]["thresholds"],
        label="AdaptNC (Uniform Window)",
        lw=2,
        color="#17becf",
        ls=(0, (3, 1, 1, 1)),
    )
    plt.plot(t, results["dtaci"]["thresholds"], label="DtACI", lw=2)
    plt.plot(
        t, results["sfogd"]["thresholds"], label="SF-OGD", lw=2, color="#9467bd", ls=":"
    )
    plt.plot(
        t, results["saocp"]["thresholds"], label="SAOCP", lw=2, color="#8c564b", ls="-."
    )
    plt.axhline(
        results["splitcp"]["threshold"],
        color="green",
        ls="--",
        lw=2,
        label="Split-CP (fixed)",
    )
    plt.axhline(
        results["shapecp"]["threshold"],
        color="tab:pink",
        ls="--",
        lw=2,
        label="Shape-CP (fixed score)",
    )
    plt.xlabel("Timestep")
    plt.ylabel("Post-update threshold")
    plt.title("Post-update thresholds")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    if output:
        plt.savefig(output, dpi=300, bbox_inches="tight")
        print(f"Saved: {output}")
    plt.show()


def plot_volumes(results, output=None):
    t = np.arange(len(results["adaptnc"]["volumes"]))
    plt.figure(figsize=(12, 5))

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

    plt.plot(t, vol, label=f"AdaptNC (inf: {np.sum(inf_mask)})", lw=2)
    plt.plot(
        t,
        vol_nr,
        label=f"AdaptNC (no replay, inf: {np.sum(inf_mask_nr)})",
        lw=2,
        ls="--",
    )
    plt.plot(
        t,
        vol_uniform,
        label=f"AdaptNC (Uniform Window, inf: {np.sum(inf_mask_uniform)})",
        lw=2,
        color="#17becf",
        ls=(0, (3, 1, 1, 1)),
    )
    plt.plot(t, vol_dt, label=f"DtACI (inf: {np.sum(inf_mask_dt)})", lw=2, ls="-.")
    plt.plot(
        t,
        vol_sf,
        label=f"SF-OGD (inf: {np.sum(inf_mask_sf)})",
        lw=2,
        color="#9467bd",
        ls=":",
    )
    plt.plot(
        t,
        vol_sa,
        label=f"SAOCP (inf: {np.sum(inf_mask_sa)})",
        lw=2,
        color="#8c564b",
        ls="-.",
    )
    plt.plot(
        t,
        vol_shape,
        label=f"Shape-CP (inf: {np.sum(inf_mask_shape)})",
        lw=2,
        color="tab:pink",
        ls="--",
    )
    plt.xlabel("Timestep")
    plt.ylabel("Post-update volume (area)")
    plt.yscale("log")
    plt.title("Region volumes (log scale)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    if output:
        plt.savefig(output, dpi=300, bbox_inches="tight")
        print(f"Saved: {output}")
    plt.show()


def plot_expert_weights(results, output=None):
    t = np.arange(results["adaptnc"]["expert_weights"].shape[0])
    labels = [
        f"γ={g:.3f}"
        for g in [0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128, 0.256, 0.512, 1.024]
    ]
    fig, axes = plt.subplots(1, 3, figsize=(20, 5))
    for i in range(len(labels)):
        axes[0].plot(
            t, results["adaptnc"]["expert_weights"][:, i], label=labels[i], lw=1
        )
        axes[1].plot(
            t,
            results["adaptnc_noreplay"]["expert_weights"][:, i],
            label=labels[i],
            lw=1,
        )
        axes[2].plot(t, results["dtaci"]["expert_weights"][:, i], label=labels[i], lw=1)
    axes[0].set_title("AdaptNC weights")
    axes[1].set_title("AdaptNC (no replay) weights")
    axes[2].set_title("DtACI weights")
    for ax in axes:
        ax.set_xlabel("Timestep")
        ax.set_ylabel("Weight")
        ax.grid(True, alpha=0.3)
    axes[2].legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=9)
    plt.tight_layout()
    if output:
        plt.savefig(output, dpi=300, bbox_inches="tight")
        print(f"Saved: {output}")
    plt.show()


def plot_runtimes(results, output=None):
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
    plt.figure(figsize=(10, 5))
    plt.bar(labels, [results["summary"][key] for key in keys])
    plt.ylabel("Runtime (seconds)")
    plt.title("Runtime comparison")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    if output:
        plt.savefig(output, dpi=300, bbox_inches="tight")
        print(f"Saved: {output}")
    plt.show()


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Plot multirotor comparison results")
    parser.add_argument(
        "--results-dir", type=str, default="multirotor_comparison_results"
    )
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    print(f"Loading {args.results_dir}")
    results = load_results(args.results_dir)

    outdir = Path(args.output_dir) if args.output_dir else None
    if outdir:
        outdir.mkdir(parents=True, exist_ok=True)
        print(f"Saving plots to {outdir}")

    plot_coverage(results, outdir / "coverage.png" if outdir else None)
    plot_local_coverage(
        results, window=100, output=outdir / "local_coverage.png" if outdir else None
    )
    plot_thresholds(results, outdir / "thresholds.png" if outdir else None)
    plot_volumes(results, outdir / "volumes.png" if outdir else None)
    plot_expert_weights(results, outdir / "expert_weights.png" if outdir else None)
    plot_runtimes(results, outdir / "runtimes.png" if outdir else None)
    plot_aci_dtaci_comparison(
        results["dtaci"],
        results["aci_experts"],
        outdir / "aci_dtaci_comparison.png" if outdir else None,
    )
    plt.show()


if __name__ == "__main__":
    main()
