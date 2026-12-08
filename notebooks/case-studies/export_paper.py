"""Rebuild the AdaptNC paper assets from versioned experiment trajectories.

Run from the repository root with ``python notebooks/case-studies/export_paper.py``.
No cached experimental results are overwritten. See the generated README for
metric definitions and the distinction between evaluation and pilot results.
"""

import argparse
import hashlib
import inspect
import json
import pickle
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from scipy.signal import lfilter
from scipy.stats import multivariate_normal

from conformal_region_designer.online.aci_baselines import ACI_GAMMAS
from conformal_region_designer.online import AdaptNC
from conformal_region_designer.online import DtACI
from conformal_region_designer.utils.comparison import ADAPTNC_IMPLEMENTATION_VERSION


ROOT = Path(__file__).resolve().parents[2]
CASES = {
    "indoor": (
        "Indoor localization",
        "indoor_localization",
        "indoor_localization_comparison_results",
        "indoor_localization_hyperparameter_selection_results",
    ),
    "social": (
        "Social navigation",
        "social_navigation",
        "comparison_results",
        "adaptnc_hyperparameter_selection_results",
    ),
    "multirotor": (
        "Multirotor tracking",
        "multirotor_experiments",
        "multirotor_comparison_results",
        "multirotor_hyperparameter_selection_results",
    ),
}
METHODS = {
    "adaptnc": ("AdaptNC", "#740cad", "-"),
    "adaptnc_noreplay": ("AdaptNC, no replay", "#ba78cf", "--"),
    "dtaci": ("DtACI", "#2288cc", "-"),
    "splitcp": ("Split-CP", "#148c83", "-"),
    "shapecp": ("Shape-CP", "#c78816", ":"),
    "adaptnc_uniform": ("AdaptNC, uniform window", "#65a86d", "--"),
    "sfogd": ("SF-OGD", "#d4573a", ":"),
    "saocp": ("SAOCP", "#80552d", "-."),
}
ORIGINAL_METHODS = list(METHODS)[:5]
CAPTIONS = {}


def configure_matplotlib(rc_path=None):
    """Apply user settings, then the case-study rc (normal local precedence).

    Read these explicitly because MPLCONFIGDIR may point at a writable cache
    directory in the execution sandbox and the command may run from repo root.
    """
    if rc_path is not None and not Path(rc_path).is_file():
        raise FileNotFoundError(rc_path)
    paths = [Path.home() / ".config/matplotlib/matplotlibrc"]
    paths.append(
        Path(rc_path) if rc_path else ROOT / "notebooks/case-studies/matplotlibrc"
    )
    used = []
    for path in paths:
        if path.is_file():
            matplotlib.rc_file(path, use_default_template=False)
            used.append(path.resolve())
    if not used:
        raise FileNotFoundError("No user or repository matplotlibrc found")
    from matplotlib import font_manager

    # Fail explicitly instead of quietly substituting a different font family.
    font_manager.findfont(
        font_manager.FontProperties(family=matplotlib.rcParams["font.family"]),
        fallback_to_default=False,
    )
    return used


def load(path, sources=None):
    content = path.read_bytes()
    if sources is not None:
        sources[str(path.relative_to(ROOT))] = hashlib.sha256(content).hexdigest()
    return json.loads(content)


def clean_json(value):
    if isinstance(value, dict):
        return {key: clean_json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean_json(item) for item in value]
    if isinstance(value, np.ndarray):
        return clean_json(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def write_json(path, value):
    path.write_text(json.dumps(clean_json(value), indent=2, allow_nan=False) + "\n")


def rolling(covered, window=100):
    """Complete centered windows; discard unsupported endpoints, never zero-pad."""
    covered = np.asarray(covered, dtype=float)
    if covered.ndim != 1 or window < 1 or window > covered.size:
        raise ValueError("rolling coverage requires a 1D stream and a valid window")
    return np.convolve(covered, np.ones(window) / window, mode="valid")


def ema(values, span=500):
    beta = 2.0 / (span + 1)
    return lfilter([beta], [1, -(1 - beta)], values, zi=[(1 - beta) * values[0]])[0]


def trajectory_metrics(result, window=100):
    covered = np.asarray(result["covered"], dtype=bool)
    # Coverage and geometry must belong to the SAME prediction, before its target.
    volumes = np.asarray(result["prediction_volumes"], dtype=float)
    thresholds = np.asarray(result["prediction_thresholds"], dtype=float)
    if not (covered.shape == volumes.shape == thresholds.shape):
        raise ValueError("prediction arrays must align")
    if np.any(np.isnan(volumes)) or np.any(np.isnan(thresholds)):
        raise ValueError("NaN prediction geometry cannot be summarized")
    finite = np.isfinite(volumes)
    finite_covered = finite & covered
    local = rolling(covered, window)
    return {
        "global_coverage_pct": 100 * np.mean(covered),
        "mean_local_coverage_pct": 100 * np.mean(local),
        "minimum_local_coverage_pct": 100 * np.min(local),
        "finite_volume": np.mean(volumes[finite]) if np.any(finite) else np.nan,
        "finite_covered_volume": np.mean(volumes[finite_covered])
        if np.any(finite_covered)
        else np.nan,
        "vacuous_pct": 100 * np.mean(np.isposinf(thresholds) | np.isposinf(volumes)),
        "runtime_s": result["runtime"],
        "step_ms": result["step_mean_ms"],
    }


def aggregate(rows):
    out = {}
    for key in rows[0]:
        values = np.array([row[key] for row in rows], dtype=float)
        out[key] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "n": len(values),
        }
    return out


def fmt(stats, digits=2):
    if not np.isfinite(stats["mean"]):
        return "--"
    return f"{stats['mean']:.{digits}f} $\\pm$ {stats['std']:.{digits}f}"


def tex_table(path, headers, rows, caption, label):
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{l" + "r" * (len(headers) - 1) + "}",
        r"\toprule",
        " & ".join(headers) + r" \\",
        r"\midrule",
    ]
    lines.extend(" & ".join(map(str, row)) + r" \\" for row in rows)
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{" + caption + "}",
        r"\label{" + label + "}",
        r"\end{table*}",
        "",
    ]
    path.write_text("\n".join(lines))


def save(fig, output, name, caption):
    fig.savefig(output / "figures" / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(output / "figures" / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    CAPTIONS[name] = caption
    print("Saved", name, flush=True)


def table_previews(output):
    """Readable previews of TeX table content without compiling a manuscript."""
    destination = output / "previews"
    destination.mkdir(exist_ok=True)
    for path in sorted((output / "tables").glob("*.tex")):
        rows = [
            line.removesuffix(r" \\").split(" & ")
            for line in path.read_text().splitlines()
            if " & " in line
        ]
        rows = [
            [cell.replace(r"\%", "%").replace(r"\_", "_") for cell in row]
            for row in rows
        ]
        fig, ax = plt.subplots(
            figsize=(12 if len(rows[0]) > 3 else 8, max(2, len(rows) * 0.31 + 1))
        )
        ax.axis("off")
        ax.set_title(path.stem.replace("_", " "))
        table = ax.table(
            cellText=rows[1:], colLabels=rows[0], cellLoc="center", loc="center"
        )
        table.auto_set_font_size(False)
        table.set_fontsize(matplotlib.rcParams["font.size"])
        table.auto_set_column_width(list(range(len(rows[0]))))
        table.scale(1, 1.3)
        fig.savefig(destination / f"{path.stem}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def load_evaluation(args, sources):
    metrics, representatives, summaries, selections = {}, {}, {}, {}
    for case, (title, directory, results_name, selection_name) in CASES.items():
        base = ROOT / "notebooks/case-studies" / directory
        path = base / results_name
        summary = load(path / "aggregate_summary.json", sources)
        selection = load(
            base / selection_name / "hyperparameter_selection.json", sources
        )
        # Plots and paper tables use the published 90% target.
        if summary["delta"] != 0.90 or selection["delta"] != 0.90:
            raise ValueError(f"{case}: paper evaluation and pilot selection require delta=0.90")
        seeds = summary["seeds"]
        if (
            len(seeds) != 50
            or len(set(seeds)) != 50
            or set(seeds) & set(selection["selection_seeds"])
        ):
            raise ValueError(
                f"{case}: require 50 distinct evaluation seeds disjoint from pilot seeds"
            )
        representative_seed = args.seed if args.seed is not None else seeds[0]
        if representative_seed not in seeds:
            raise ValueError("representative seed must belong to the evaluation set")
        grouped = {method: [] for method in METHODS}
        grouped.update({f"aci_{gamma:g}": [] for gamma in ACI_GAMMAS})
        representatives[case] = {"seed": representative_seed}
        for seed in seeds:
            signature = None
            for method in METHODS:
                result = load(path / f"{method}_results_seed_{seed}.json", sources)
                if signature is None:
                    signature = result["common_run_signature"]
                if result["common_run_signature"] != signature:
                    raise ValueError(f"{case}/{seed}: mismatched method inputs")
                if (
                    method.startswith("adaptnc")
                    and result["method_params"]["implementation_version"]
                    != ADAPTNC_IMPLEMENTATION_VERSION
                ):
                    raise ValueError(f"{case}/{seed}: outdated AdaptNC result")
                grouped[method].append(trajectory_metrics(result, args.local_window))
                if seed == representative_seed:
                    representatives[case][method] = result
            sweep = load(path / f"aci_experts_results_seed_{seed}.json", sources)
            if sweep["common_run_signature"] != signature:
                raise ValueError(f"{case}/{seed}: mismatched ACI sweep inputs")
            if {float(gamma) for gamma in sweep["experts"]} != set(ACI_GAMMAS):
                raise ValueError(f"{case}/{seed}: incomplete ACI expert grid")
            for gamma, result in sweep["experts"].items():
                grouped[f"aci_{float(gamma):g}"].append(
                    trajectory_metrics(result, args.local_window)
                )
        metrics[case] = {method: aggregate(rows) for method, rows in grouped.items()}
        summaries[case] = summary
        selections[case] = selection
        print("Validated 50 seeds:", title, flush=True)
    return metrics, representatives, summaries, selections


def load_export_for_restyling(args, sources):
    """Reuse validated metrics while reloading only representative trajectories."""
    manifest = load(args.output / "manifest.json")
    if args.local_window != manifest["local_window"]:
        raise ValueError("Restyling cannot change metric definitions")
    sources.update(manifest["sources_sha256"])
    metrics = load(args.output / "data/evaluation_metrics.json")
    representatives, summaries, selections = {}, {}, {}
    for case, (_title, directory, results_name, selection_name) in CASES.items():
        base = ROOT / "notebooks/case-studies" / directory
        summaries[case] = load(base / results_name / "aggregate_summary.json")
        selections[case] = load(base / selection_name / "hyperparameter_selection.json")
        seed = manifest["representative_seeds"][case]
        if args.seed is not None and args.seed != seed:
            raise ValueError("Restyling cannot change the representative seed")
        representatives[case] = {"seed": seed}
        for method in METHODS:
            path = base / results_name / f"{method}_results_seed_{seed}.json"
            expected = sources[str(path.relative_to(ROOT))]
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError("Source trajectories changed; run a full export")
            representatives[case][method] = load(path)
    args.reuse_gmm = True
    return metrics, representatives, summaries, selections


def evaluation_tables(args, metrics, summaries, selections):
    table_dir = args.output / "tables"
    for case, (title, *_rest) in CASES.items():
        rows = []
        for method, values in metrics[case].items():
            label = (
                METHODS[method][0]
                if method in METHODS
                else r"ACI ($\gamma=" + method[4:] + " $)"
            )
            digits = 4 if case == "multirotor" else 2
            rows.append(
                [
                    label,
                    fmt(values["global_coverage_pct"]),
                    fmt(values["mean_local_coverage_pct"]),
                    fmt(values["finite_volume"], digits),
                    fmt(values["finite_covered_volume"], digits),
                    fmt(values["vacuous_pct"]),
                ]
            )
        tex_table(
            table_dir / f"table_1_{case}.tex",
            [
                "Method",
                "Global (\\%)",
                "Local (\\%)",
                "Finite vol.",
                "Finite covered vol.",
                "Vacuous (\\%)",
            ],
            rows,
            f"{title}: prediction-time metrics, mean and population standard deviation across 50 evaluation seeds. Local coverage uses complete {args.local_window}-step windows. Finite volume excludes unbounded regions; finite covered volume additionally conditions on coverage. Vacuity is reported separately.",
            f"tab:updated_{case}",
        )
    runtime_rows = []
    for method in METHODS:
        runtime_rows.append(
            [METHODS[method][0]]
            + [fmt(metrics[case][method]["step_ms"], 3) for case in CASES]
        )
    for method, path_name, label in [
        ("adaptnc", "fast_path", "AdaptNC: threshold path"),
        ("adaptnc", "slow_path", "AdaptNC: score path"),
        ("adaptnc_noreplay", "fast_path", "No replay: threshold path"),
        ("adaptnc_noreplay", "slow_path", "No replay: score path"),
    ]:
        cells = []
        for case in CASES:
            values = [
                row[f"{method}_{path_name}_mean_ms"]
                for row in summaries[case]["per_seed_summaries"]
            ]
            cells.append(fmt({"mean": np.mean(values), "std": np.std(values)}, 3))
        runtime_rows.append([label] + cells)
    tex_table(
        table_dir / "table_2_runtime.tex",
        ["Method / path (ms)"] + [value[0] for value in CASES.values()],
        runtime_rows,
        "Recorded mean per-step runtimes across 50 seeds (mean and population standard deviation). Path rows condition on the indicated update path; whole-run step times use each method's recorded timing scope. Cached runs may have different machine load, so these are not controlled hardware benchmarks.",
        "tab:updated_runtime",
    )
    rows = [
        [
            CASES[case][0],
            str(sel["selected"]["window_size"]),
            str(sel["selected"]["update_period"]),
            str(sel["num_selection_seeds"]),
        ]
        for case, sel in selections.items()
    ]
    tex_table(
        table_dir / "selected_hyperparameters.tex",
        ["Case study", "$W$", "$t_s$", "Pilot seeds"],
        rows,
        "Joint grid-search selections. Pilot seeds are disjoint from the 50 evaluation seeds.",
        "tab:selected_parameters",
    )


def coverage_figures(args, representatives):
    for local, number in [(True, 2), (False, 3)]:
        for expanded in [False, True]:
            fig, axes = plt.subplots(1, 3, figsize=(11.8, 2.9), sharey=True)
            methods = list(METHODS) if expanded else ORIGINAL_METHODS
            for ax, (case, (title, *_rest)) in zip(axes, CASES.items()):
                for method in methods:
                    label, color, style = METHODS[method]
                    covered = np.asarray(representatives[case][method]["covered"])
                    if local:
                        values = rolling(covered, args.local_window)
                        time = np.arange(len(values)) + (args.local_window - 1) / 2
                        ax.plot(time, values, color=color, lw=0.5, alpha=0.15)
                        values = ema(values)
                    else:
                        time = np.arange(1, len(covered) + 1)
                        values = np.cumsum(covered) / time
                    ax.plot(time, values, label=label, color=color, ls=style, lw=1.2)
                ax.axhline(0.9, color="#c42828", ls="--", lw=1, label="Target 90%")
                ax.set(title=title, xlabel="Timestep", ylim=(-0.02, 1.02))
            axes[0].set_ylabel("Local coverage" if local else "Cumulative coverage")
            handles, labels = axes[0].get_legend_handles_labels()
            fig.legend(
                handles,
                labels,
                loc="lower center",
                ncol=5,
                fontsize=7,
                bbox_to_anchor=(0.5, -0.13),
            )
            fig.tight_layout()
            suffix = "_extended" if expanded else ""
            save(
                fig,
                args.output,
                f"figure_{number:02d}_{'local' if local else 'global'}_coverage{suffix}",
                f"Prediction-time {'local' if local else 'cumulative'} coverage for a prespecified evaluation seed ({next(iter(representatives.values()))['seed']})."
                + (
                    f" Faint lines use complete centered {args.local_window}-step windows; solid lines apply EMA span 500. Unsupported endpoints are omitted."
                    if local
                    else ""
                ),
            )
    for number, case in [(10, "indoor"), (11, "social"), (12, "multirotor")]:
        fig, axes = plt.subplots(3, 1, figsize=(6.6, 5), sharex=True)
        cmap = plt.get_cmap("turbo")
        for ax, method in zip(axes, ["adaptnc", "adaptnc_noreplay", "dtaci"]):
            result = representatives[case][method]
            weights = np.asarray(result["expert_weights"])
            weights = weights / weights.sum(axis=1, keepdims=True)
            gammas = result["method_params"]["gamma_candidates"]
            for i, gamma in enumerate(gammas):
                ax.plot(
                    weights[:, i],
                    lw=0.7,
                    color=cmap(i / (len(gammas) - 1)),
                    label=f"{gamma:g}",
                )
            ax.set(ylabel="Probability", title=METHODS[method][0], ylim=(0, 1))
        axes[-1].set_xlabel("Timestep")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            title=r"$\gamma$",
            ncol=5,
            fontsize=7,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.01),
        )
        fig.tight_layout(rect=(0, 0.11, 1, 1))
        save(
            fig,
            args.output,
            f"figure_{number:02d}_experts_{case}",
            f"Normalized post-observation expert probabilities in {CASES[case][0].lower()}, evaluation seed {representatives[case]['seed']}. The replacement controller inherits learned probabilities before replay.",
        )


def schematic(args):
    fig, ax = plt.subplots(figsize=(10.8, 2.5))
    ax.set(xlim=(0, 10.8), ylim=(0, 2.5))
    ax.axis("off")
    boxes = [
        (0.1, "Prepare region\nusing past data"),
        (2.8, "Observe target\nand evaluate coverage"),
        (5.5, "Update threshold\nand expert weights"),
        (8.2, "Periodic score refit\nand recent-data replay"),
    ]
    for x, text in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x, 0.8),
                2.4,
                1,
                boxstyle="round,pad=0.05",
                facecolor="#eee6f7",
                edgecolor="#740cad",
            )
        )
        ax.text(x + 1.2, 1.3, text, ha="center", va="center", fontsize=9)
    for left, right in zip(boxes[:-1], boxes[1:]):
        ax.add_patch(
            FancyArrowPatch(
                (left[0] + 2.4, 1.3),
                (right[0], 1.3),
                arrowstyle="->",
                mutation_scale=12,
            )
        )
    ax.annotate(
        "State for the next prediction",
        xy=(1.3, 0.75),
        xytext=(9.4, 0.25),
        ha="center",
        arrowprops={
            "arrowstyle": "->",
            "connectionstyle": "angle,angleA=180,angleB=-90,rad=12",
        },
        fontsize=8,
    )
    save(
        fig,
        args.output,
        "figure_01_framework",
        "Predict, observe, evaluate, then update. Periodic score adaptation and replay take effect at the next prediction; the realized target cannot change its own prediction region.",
    )


def selection_tables(args, sources):
    for case, (title, directory, _results_name, selection_name) in CASES.items():
        path = ROOT / "notebooks/case-studies" / directory / selection_name
        summary = load(path / "sensitivity_summary.json", sources)
        selected = load(path / "hyperparameter_selection.json", sources)["selected"]
        rows = []
        full_rows = []
        for entry in summary["grid"].values():
            row = [str(entry["window_size"]), str(entry["update_period"])]
            for metric in [
                "final_coverage",
                "mean_local_coverage",
                "mean_finite_volume",
                "vacuous_fraction",
            ]:
                factor = 1 if metric == "mean_finite_volume" else 100
                row.append(
                    fmt(
                        {
                            "mean": factor * entry[metric + "_mean"],
                            "std": factor * entry[metric + "_std"],
                        },
                        4
                        if metric == "mean_finite_volume" and case == "multirotor"
                        else 2,
                    )
                )
            full_rows.append(row)
            if (
                entry["window_size"] == selected["window_size"]
                or entry["update_period"] == selected["update_period"]
            ):
                rows.append(row)
        headers = [
            "$W$",
            "$t_s$",
            "Global (\\%)",
            "Local (\\%)",
            "Finite vol.",
            "Vacuous (\\%)",
        ]
        caption = f"{title}: sensitivity slices through the selected configuration, computed from three pilot rollouts. These are validation results, not the 50-seed evaluation. Fixed-window and fixed-period slices share one intersection row."
        tex_table(
            args.output / "tables" / f"table_5_sensitivity_{case}.tex",
            headers,
            rows,
            caption,
            f"tab:sensitivity_{case}",
        )
        tex_table(
            args.output / "tables" / f"full_grid_{case}.tex",
            headers,
            full_rows,
            f"{title}: complete 42-configuration pilot grid.",
            f"tab:grid_{case}",
        )


def configuration_tables(args, sources):
    # Inspect the actual implementation and checkpoint metadata, rather than
    # copying potentially stale parameter values out of the published paper.
    from conformal_region_designer.case_studies.social_navigation.sim import (
        NavigationSimulator,
        SocialForceAgent,
    )

    defaults = inspect.signature(SocialForceAgent).parameters
    rows = [
        [name.replace("_", r"\_"), str(defaults[name].default)]
        for name in [
            "relaxation_time",
            "desired_speed",
            "cooperation_radius",
            "repulsion_strength",
            "anticipation_time",
            "anisotropy_lambda",
            "anisotropy_c",
            "boundary_repulsion_strength",
            "boundary_repulsion_range",
        ]
    ]
    rows += [
        ["max speed", r"$1.3\,v^0$"],
        ["repulsion range", "cooperation radius unless explicitly overridden"],
    ]
    environment_defaults = inspect.signature(NavigationSimulator).parameters
    speed_mean = environment_defaults["desired_speed_mean"].default
    speed_std = environment_defaults["desired_speed_std"].default
    rows.append(
        [
            "sampled desired speed",
            rf"$\max(0.1,\mathcal{{N}}({speed_mean},{speed_std}^2))$",
        ]
    )
    tex_table(
        args.output / "tables/table_3_simulation.tex",
        ["Parameter", "Implementation default"],
        rows,
        "Social-force model defaults from the current implementation. Cooperation radius changes during evaluation; desired-speed sampling is configured by the environment.",
        "tab:social_parameters",
    )
    checkpoint = ROOT / "notebooks/case-studies/social_navigation/navigation_predictor"
    metadata = {}
    for name in ["metadata.pkl", "model_info.pkl"]:
        path = checkpoint / name
        sources[str(path.relative_to(ROOT))] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        with path.open("rb") as file:
            metadata[name] = pickle.load(file)
    write_json(args.output / "data/social_predictor_metadata.json", metadata)
    rows = []
    seen_keys = set()
    for name, value in metadata.items():
        for key, item in value.items():
            if isinstance(item, (str, int, float)) and key in {
                "hidden_dim",
                "dropout_rate",
                "sequence_length",
                "tau",
                "n_epochs",
                "batch_size",
                "learning_rate",
                "weight_decay",
            }:
                if key not in seen_keys:
                    rows.append([key.replace("_", r"\_"), str(item)])
                    seen_keys.add(key)
    tex_table(
        args.output / "tables/table_4_predictor.tex",
        ["Checkpoint metadata", "Value"],
        rows,
        "Training and architecture settings recorded with the social-navigation checkpoint. Complete metadata is exported alongside the tables.",
        "tab:social_predictor",
    )


def snapshots(args, representatives, selections, sources):
    case = "multirotor"
    seed = representatives[case]["seed"]
    base = ROOT / "notebooks/case-studies/multirotor_experiments"
    path = (
        base
        / "multirotor_comparison_results/residual_cache"
        / f"residuals_seed_{seed}_T_6000_kcal_10000.npz"
    )
    sources[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path, allow_pickle=False) as data:
        residuals = data["stream_residuals"].copy()
        calibration = data["calibration_residuals"].copy()
    selected = selections[case]["selected"]
    np.random.seed(seed)
    method = AdaptNC(
        delta=0.90,
        gamma_candidates=list(ACI_GAMMAS),
        window_size=selected["window_size"],
        update_period=selected["update_period"],
        calibration_data=[(np.zeros(1), z) for z in calibration],
        bw_factor=1.0,
    )
    times = [720, 1560, 3120]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))
    records = []
    dtaci = representatives[case]["dtaci"]
    for t in range(max(times) + 1):
        prediction = method.prepare_prediction(np.zeros(1))
        if t in times:
            ax = axes[times.index(t)]
            q = dtaci["prediction_thresholds"][t]
            points = residuals[max(0, t - 100) : t]
            ax.scatter(points[:, 0], points[:, 1], s=4, color="gray", alpha=0.25)
            annotations = []
            if np.isposinf(prediction.threshold):
                annotations.append("AdaptNC: unbounded")
            elif prediction.volume == 0:
                annotations.append("AdaptNC: empty")
            else:
                for shape in method.current_pcr.shapes:
                    shape.plot(ax, color=METHODS["adaptnc"][1], lw=2, label="AdaptNC")
            if np.isposinf(q):
                annotations.append("DtACI: unbounded")
            elif q < 0:
                annotations.append("DtACI: empty")
            else:
                ax.add_patch(
                    Circle(
                        (0, 0),
                        q,
                        fill=False,
                        color=METHODS["dtaci"][1],
                        lw=1.5,
                        label="DtACI",
                    )
                )
            ax.scatter(
                *residuals[t],
                marker="*",
                s=50,
                color="black",
                label="Realized residual",
                zorder=5,
            )
            if annotations:
                ax.text(
                    0.03,
                    0.97,
                    "\n".join(annotations),
                    transform=ax.transAxes,
                    va="top",
                    fontsize=7,
                )
            ax.set(title=f"t = {t}", xlabel="x residual (m)", ylabel="y residual (m)")
            ax.set_aspect("equal", adjustable="datalim")
            records.append(
                {
                    "t": t,
                    "adaptnc_threshold": prediction.threshold,
                    "dtaci_threshold": q,
                    "adaptnc_volume": prediction.volume,
                    "residual": residuals[t],
                }
            )
        method.update(np.zeros(1), residuals[t], prediction)
    legend_entries = {}
    for ax in axes:
        handles, labels = ax.get_legend_handles_labels()
        legend_entries.update(zip(labels, handles))
    fig.legend(
        legend_entries.values(),
        legend_entries.keys(),
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(
        fig,
        args.output,
        "figure_04_regions",
        f"Fresh reconstruction of prediction regions for multirotor evaluation seed {seed}, at the original snapshot indices. Gray points are past residuals. Unbounded and empty sets are identified explicitly. Geometry is reconstructed with a fixed random seed; it is not a stored polygon from the cached evaluation.",
    )
    write_json(args.output / "data/region_snapshots.json", records)


def gmm(args):
    # Match the original notebook's stream, while fixing pair calibration and
    # using the public predict/observe protocol with the current implementation.
    rng = np.random.default_rng(7)
    count, calibration_count = 7000, 200
    mean1, mean2 = [1, -1.2], [-1, 1.2]
    cov1, cov2 = [[1.2, 0.6], [0.6, 0.9]], [[0.8, -0.3], [-0.3, 1.1]]
    distributions = [multivariate_normal(mean1, cov1), multivariate_normal(mean2, cov2)]
    time = np.arange(count)
    weights = 1 / (1 + np.exp(-30 * (time - (count - 1) / 2) / (count - 1)))
    stream = np.array(
        [
            rng.multivariate_normal(mean2, cov2)
            if rng.random() < w
            else rng.multivariate_normal(mean1, cov1)
            for w in weights
        ]
    )
    scores = np.array([-dist.logpdf(stream) for dist in distributions])
    # Common random numbers make the diagnostic Monte Carlo quantiles stable
    # across neighboring weights. This is a diagnostic, not a fitted controller.
    mc = np.random.default_rng(42)
    uniforms = mc.random(10000)
    component1 = mc.multivariate_normal(mean1, cov1, size=10000)
    component2 = mc.multivariate_normal(mean2, cov2, size=10000)
    component_scores = np.array(
        [[-dist.logpdf(component1), -dist.logpdf(component2)] for dist in distributions]
    )
    rounded = np.round(weights, 4)
    quantiles = np.zeros((2, count))
    for w in np.unique(rounded):
        values = np.where(
            (uniforms < w)[None, :], component_scores[:, 1], component_scores[:, 0]
        )
        quantiles[:, rounded == w] = np.quantile(values, 0.9, axis=1)[:, None]
    alpha_star = np.array(
        [
            [1 - np.mean(scores[a, : t + 1] <= quantiles[a, t]) for t in range(count)]
            for a in range(2)
        ]
    )
    fig, ax = plt.subplots(figsize=(5, 4))
    dots = ax.scatter(
        *stream.T, c=time, s=3, cmap="viridis", rasterized=True, alpha=0.6
    )
    fig.colorbar(dots, ax=ax, label="Timestep")
    ax.set(xlabel="$z_1$", ylabel="$z_2$")
    ax.set_aspect("equal")
    save(
        fig,
        args.output,
        "figure_06_gmm_stream",
        "Synthetic stream, seed 7: 7000 samples from the notebook's sigmoid-shifting two-component Gaussian mixture. Color denotes time.",
    )
    fig, axes = plt.subplots(3, 1, figsize=(6, 4.8), sharex=True)
    for a in range(2):
        axes[a].plot(
            time, scores[a], lw=0.3, alpha=0.2, color=["#2288cc", "#148c83"][a]
        )
        axes[a].plot(time, ema(scores[a], 200), lw=1, color=["#2288cc", "#148c83"][a])
        axes[a].set_ylabel(f"Score $s_{a + 1}$")
    axes[2].plot(time, weights, color="black")
    axes[2].set(ylabel="$w_t$", xlabel="Timestep")
    fig.tight_layout()
    save(
        fig,
        args.output,
        "figure_07_gmm_scores",
        "Negative log-density scores for the two Gaussian components and the mixture weight. Bold lines smooth the raw scores with EMA span 200.",
    )
    sl = slice(calibration_count, None)
    test_time = time[sl]
    gap = alpha_star[0] - alpha_star[1]
    fig, axes = plt.subplots(2, 1, figsize=(6, 3.5), sharex=True)
    axes[0].plot(test_time, gap[sl], color="#740cad")
    axes[0].set_ylabel(r"$\widehat\alpha^*_{1,t}-\widehat\alpha^*_{2,t}$")
    axes[1].plot(test_time, np.gradient(weights)[sl], color="black")
    axes[1].set(ylabel=r"$\Delta w_t$", xlabel="Timestep")
    fig.tight_layout()
    save(
        fig,
        args.output,
        "figure_05_gmm_shock",
        "Difference in history-relative effective miscoverage between the two diagnostic scores, with the per-step change in mixture weight. Instantaneous quantiles use 10000 Monte Carlo draws and mixture weights rounded to four decimals.",
    )
    fig, axes = plt.subplots(3, 1, figsize=(6, 4.8), sharex=True)
    for a in range(2):
        axes[0].plot(test_time, quantiles[a, sl], label=f"Score {a + 1}")
        axes[1].plot(test_time, alpha_star[a, sl])
    axes[0].set_ylabel("90% quantile")
    axes[0].legend()
    axes[1].set_ylabel(r"$\widehat\alpha^*_t$")
    axes[1].axhline(0.1, color="red", ls="--", lw=0.8)
    axes[2].plot(test_time, gap[sl], color="#740cad")
    axes[2].set(ylabel="Difference", xlabel="Timestep")
    fig.tight_layout()
    save(
        fig,
        args.output,
        "figure_08_gmm_calibration",
        "Instantaneous score quantiles, effective miscoverage levels relative to accumulated history, and their difference. This diagnostic uses the current target sample in its descriptive empirical CDF; it is not a prediction rule.",
    )
    cal = [(np.zeros(1), z) for z in stream[:calibration_count]]
    controllers = [
        DtACI(
            score_fn=lambda _x, z, dist=dist: -dist.logpdf(z),
            delta=0.90,
            gamma_candidates=list(ACI_GAMMAS),
            window_size=100,
            calibration_data=cal,
        )
        for dist in distributions
    ]
    np.random.seed(7)
    controllers.append(
        AdaptNC(
            delta=0.90,
            gamma_candidates=list(ACI_GAMMAS),
            window_size=100,
            update_period=10,
            calibration_data=cal,
            bw_factor=1.0,
        )
    )
    cache_path = args.output / "data/gmm_diagnostics.npz"
    if args.reuse_gmm:
        with np.load(cache_path, allow_pickle=False) as cached:
            if not np.array_equal(cached["stream"], stream):
                raise ValueError(
                    "GMM cache does not match the configured synthetic stream"
                )
            covered = cached["covered"].copy()
        if covered.shape != (3, count - calibration_count):
            raise ValueError("GMM cache has an incompatible evaluation horizon")
    else:
        covered = np.zeros((3, count - calibration_count), dtype=bool)
        for i, z in enumerate(stream[calibration_count:]):
            for a, method in enumerate(controllers):
                covered[a, i] = method.observe_next_point(np.zeros(1), z)
            if i % 1000 == 0:
                print(f"GMM evaluation: {i}/{count - calibration_count}", flush=True)
    fig, axes = plt.subplots(2, 1, figsize=(6, 4.3), sharex=True)
    for a, label in enumerate(["DtACI: score 1", "DtACI: score 2", "AdaptNC"]):
        axes[0].plot(
            test_time,
            np.cumsum(covered[a]) / np.arange(1, covered.shape[1] + 1),
            label=label,
            lw=1,
        )
        loc = rolling(covered[a], 200)
        axes[1].plot(test_time[: len(loc)] + 99.5, loc, lw=0.7)
    for ax in axes:
        ax.axhline(0.9, color="red", ls="--", lw=0.8)
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("Cumulative coverage")
    axes[0].legend(fontsize=7)
    axes[1].set(ylabel="Local coverage (200)", xlabel="Timestep")
    fig.tight_layout()
    save(
        fig,
        args.output,
        "figure_09_gmm_coverage",
        "Fresh Gaussian-mixture experiment with current controllers. Calibration uses the first 200 observations; coverage is measured before each update. AdaptNC uses W=100 and score-update period 10, following the toy notebook; these settings were not tuned on the robotics validation rollouts.",
    )
    if not args.reuse_gmm:
        np.savez_compressed(
            cache_path,
            stream=stream,
            weights=weights,
            scores=scores,
            quantiles=quantiles,
            alpha_star=alpha_star,
            covered=covered,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output/paper_update")
    parser.add_argument(
        "--paper-source",
        type=Path,
        default=ROOT.parent / "overleaf_adapt_nc_paper",
        help="Paper source tree whose graphics paths and original artwork are matched",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Default: first evaluation seed; never selected by performance",
    )
    parser.add_argument("--local-window", type=int, default=100)
    parser.add_argument(
        "--restyle",
        action="store_true",
        help="Reuse validated export metrics and GMM coverage to change figure style",
    )
    parser.add_argument(
        "--matplotlibrc",
        type=Path,
        default=None,
        help="Explicit style file; default overlays case-study rc on user rc",
    )
    parser.add_argument(
        "--reuse-gmm",
        action="store_true",
        help="Restyle completed synthetic coverage instead of rerunning controllers",
    )
    parser.add_argument(
        "--skip-reruns",
        action="store_true",
        help="Only export assets derivable from stored results",
    )
    args = parser.parse_args()
    args.output = args.output.resolve()
    for directory in ["figures", "tables", "data"]:
        (args.output / directory).mkdir(parents=True, exist_ok=True)
    style_paths = configure_matplotlib(args.matplotlibrc)
    print(
        "Matplotlib style:",
        style_paths[-1],
        matplotlib.rcParams["font.family"],
        flush=True,
    )
    sources = {}
    loader = load_export_for_restyling if args.restyle else load_evaluation
    metrics, representatives, summaries, selections = loader(args, sources)
    write_json(args.output / "data/evaluation_metrics.json", metrics)
    evaluation_tables(args, metrics, summaries, selections)
    selection_tables(args, sources)
    configuration_tables(args, sources)
    table_previews(args.output)
    if args.paper_source.is_dir() and not args.skip_reruns:
        from conformal_region_designer.utils.paper_figures import (
            clean_paper_outputs,
            render_paper_figures,
        )

        candidate_path = args.output / "data/region_candidates.json"
        if not candidate_path.exists():
            default_candidate = ROOT / "output/paper_update/data/region_candidates.json"
            if not default_candidate.exists():
                subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "notebooks/case-studies/find_paper_regions.py"),
                    ],
                    cwd=ROOT,
                    check=True,
                )
            if candidate_path != default_candidate:
                shutil.copy2(default_candidate, candidate_path)
        if (
            not args.reuse_gmm
            or not (args.output / "data/gmm_diagnostics.npz").exists()
        ):
            gmm(args)
        CAPTIONS.update(
            render_paper_figures(
                ROOT, args.paper_source, args.output, representatives, sources
            )
        )
        clean_paper_outputs(args.output)
    else:
        schematic(args)
        coverage_figures(args, representatives)
        if not args.skip_reruns:
            snapshots(args, representatives, selections, sources)
            gmm(args)
    mapping_path = args.output / "data/paper_figure_mapping.json"
    paper_mapping = load(mapping_path) if mapping_path.exists() else {}
    captions = "\n\n".join(
        r"\begin{figure*}[t]\centering"
        + "\n"
        + r"\includegraphics["
        + paper_mapping.get(name, {}).get("latex_graphics_options", r"width=\textwidth")
        + "]{"
        + paper_mapping.get(name, {}).get("media_path", "figures/" + name + ".pdf")
        + "}"
        + "\n"
        + r"\caption{"
        + caption.replace("%", r"\%").replace("_", r"\_")
        + "}\n"
        + r"\label{fig:"
        + name
        + "}\n"
        + r"\end{figure*}"
        for name, caption in sorted(CAPTIONS.items())
    )
    (args.output / "figures.tex").write_text(captions + "\n")
    write_json(
        args.output / "manifest.json",
        {
            "source_paper": "https://arxiv.org/html/2602.01629v2",
            "paper_source_directory": str(args.paper_source.resolve()),
            "git_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "export_script_sha256": hashlib.sha256(
                Path(__file__).read_bytes()
            ).hexdigest(),
            "representative_seeds": {
                case: value["seed"] for case, value in representatives.items()
            },
            "local_window": args.local_window,
            "population_std_ddof": 0,
            "matplotlibrc": {
                str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in style_paths
            },
            "gmm_coverage_reused": args.reuse_gmm,
            "figures": CAPTIONS,
            "sources_sha256": sources,
            "reruns_enabled": not args.skip_reruns,
        },
    )
    (args.output / "README.md").write_text(
        "# AdaptNC paper update\n\nSource layout: https://arxiv.org/html/2602.01629v2\n\nRegenerate with `python notebooks/case-studies/export_paper.py`.\n\nThe export validates 50 distinct evaluation seeds per task, disjoint pilot seeds, matching per-seed method input signatures, and the current AdaptNC implementation. Input hashes are recorded in manifest.json. Generated files never overwrite cached experimental results.\n\n## Figure mapping\n\n"
        + "\n".join(
            f"- `{paper_mapping.get(name, {}).get('media_path', 'figures/' + name + '.pdf')}`: {caption}"
            for name, caption in sorted(CAPTIONS.items())
        )
        + "\n\n## Tables and metric definitions\n\nTables 1 and 2 use the full 50-seed evaluation. Each task has a Table 1 fragment, including all ten fixed ACI experts. Table 2 reports recorded runtimes with each method's existing timing scope; cached timings are not a controlled hardware benchmark. Tables 3 and 4 come from the current social simulation implementation and checkpoint metadata. Table 5 contains slices of the completed three-pilot joint grid through the selected configuration, replacing the old one-at-a-time sensitivity protocol. Full pilot grids and selected parameters are also included.\n\nAll geometry metrics use prediction_volumes and prediction_thresholds, paired with the corresponding pre-update coverage event. Finite volume averages over all finite predictions. Finite covered volume additionally requires that the target was covered. Neither includes unbounded sets; the vacuous percentage is reported separately. Local coverage uses only complete centered windows, without zero-padding endpoints. Each scalar is computed per seed, then averaged with population standard deviation across seeds. These volume and local-coverage definitions can differ from older notebook summaries.\n\nThe region figure is a fresh, seeded reconstruction of the first evaluation rollout at explicitly selected illustrative snapshot indices; cached results do not retain polygons. It is explicitly not an exact reconstruction of historical Monte Carlo randomness. GMM figures are freshly rerun with valid pair calibration and the current prediction protocol. The original notebook's unsupported decay_rate argument is omitted. When the paper source is supplied, Figure 1 preserves its original vector artwork and the remaining figures reuse the original notebook plotting code. The media/ tree mirrors the graphics paths referenced by the paper. Figure 4 uses three selected finite geometries from one chronological run; its qualitative selection does not alter the quantitative evaluation.\n\nUse graphicx and booktabs in the manuscript. figures.tex provides captioned figure fragments; tables/*.tex provide standalone table fragments. No manuscript is compiled or modified.\n"
    )
    with (args.output / "README.md").open("a") as file:
        file.write(
            "\nThe exporter loads the user matplotlibrc, then the case-study matplotlibrc (local settings take precedence). Use --matplotlibrc to select another style explicitly. A writable MPLCONFIGDIR changes the font-cache location only, not these explicit style choices. The configured font must be installed; silent font fallback is rejected. Use --restyle after a complete export to reuse validated metrics and synthetic coverage while rebuilding the figures.\n"
        )
    shutil.make_archive(str(args.output), "zip", root_dir=args.output)
    print("Export complete:", args.output, flush=True)


if __name__ == "__main__":
    main()
