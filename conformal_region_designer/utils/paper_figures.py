"""Render updated data with the plotting cells that produced the paper artwork.

Only explicitly selected plotting functions/cells are executed. Training, old
online controllers, file loading, and notebook-wide side effects are excluded.
"""

import ast
import difflib
import hashlib
import json
import re
import shutil
from pathlib import Path
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal


PAPER_MEDIA = {
    "figure_01_framework": "media/figures/AdaptNC_Figure.pdf",
    "figure_02_local_coverage": "media/results/Local_Coverage_Plot.pdf",
    "figure_03_global_coverage": "media/results/Coverage_Plot.pdf",
    "figure_04_regions": "media/results/Snapshots.pdf",
    "figure_05_gmm_shock": "media/results/gmm_alpha_star_d_shift.pdf",
    "figure_06_gmm_stream": "media/appendix/gmm/GMM_stream.pdf",
    "figure_07_gmm_scores": "media/appendix/gmm/GMM_liklihood_vs_weights.pdf",
    "figure_08_gmm_calibration": "media/appendix/gmm/GMM_alpha_star_comparison.pdf",
    "figure_09_gmm_coverage": "media/appendix/gmm/GMM_local_coverage_comparison.pdf",
    "figure_10_experts_indoor": "media/appendix/indoor_localization/Expert_Weights_Indoor_Localization.pdf",
    "figure_11_experts_social": "media/appendix/social_navigation/Expert_Weights_Social_Navigation.pdf",
    "figure_12_experts_multirotor": "media/appendix/multirotor/Expert_Weights_Multirotor_Degradation.pdf",
}
SCENARIOS = {
    "indoor": "Indoor Localization",
    "social": "Social Navigation",
    "multirotor": "Multirotor Degradation",
}
ORIGINAL_METHODS = ["adaptnc", "adaptnc_noreplay", "dtaci", "splitcp"]
COVERAGE_METHODS = [*ORIGINAL_METHODS, "saocp"]


def clean_paper_outputs(output):
    """Remove superseded exports while retaining canonical PDFs and PNGs."""
    output = Path(output)
    obsolete = [
        output / "figures" / f"{name}_extended.{extension}"
        for name in ["figure_02_local_coverage", "figure_03_global_coverage"]
        for extension in ["pdf", "png"]
    ]
    obsolete.extend(output / "figures" / f"{name}.pdf" for name in PAPER_MEDIA)
    obsolete.extend((output / "previews").glob("region_candidates*.png"))
    removed = []
    # Only remove duplicate PDF aliases after their canonical counterpart exists.
    if not all((output / path).is_file() for path in PAPER_MEDIA.values()):
        raise ValueError("Canonical paper PDFs must exist before cleanup")
    for path in obsolete:
        if path.is_file():
            path.unlink()
            removed.append(str(path.relative_to(output)))
    return removed


def notebook_cells(path, sources):
    content = path.read_bytes()
    sources[str(path)] = hashlib.sha256(content).hexdigest()
    return json.loads(content)["cells"]


def plotting_namespace(cells):
    """Extract the canonical palette, turbo interpolation, and plot functions."""
    allowed_functions = {
        "RGB_to_rgb",
        "interpolate",
        "interpolate_or_clip",
        "plot_global_coverage_grid",
        "plot_local_coverage_grid",
        "plot_expert_weights_for_scenario",
    }
    allowed_assignments = {
        "YELLOW",
        "HCL_YELLOW",
        "BLUE",
        "HCL_BLUE",
        "HCD_BLUE",
        "HCL_GREEN",
        "ORANGE",
        "HCL_ORANGE",
        "HCD_PURPLE",
        "PURPLE",
        "LIGHT_PURPLE",
        "DARK_BLUE",
        "DRAB_GREEN",
        "METHOD_STYLES",
        "GAMMA_CANDIDATES",
        "turbo_colormap_data",
    }
    namespace = {"np": np, "pd": pd, "plt": plt}
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        for node in ast.parse("".join(cell["source"])).body:
            keep = isinstance(node, ast.FunctionDef) and node.name in allowed_functions
            if isinstance(node, ast.Assign):
                keep = all(
                    isinstance(target, ast.Name) and target.id in allowed_assignments
                    for target in node.targets
                )
            if keep:
                exec(
                    compile(
                        ast.Module(body=[node], type_ignores=[]),
                        "paper_notebook_plots",
                        "exec",
                    ),
                    namespace,
                )
    missing = allowed_functions - namespace.keys()
    if missing:
        raise ValueError(f"Missing original plotting functions: {sorted(missing)}")
    return namespace


def complete_centered_windows(covered, window=100):
    """Preserve the notebook's x coordinates without zero-padding artifacts."""
    values = np.convolve(
        np.asarray(covered, dtype=float), np.ones(window) / window, mode="valid"
    )
    result = np.full(len(covered), np.nan)
    start = window // 2
    result[start : start + len(values)] = values
    return result


def execute_plot_cell(cell, namespace, save_callback):
    """Execute plotting statements up to the first original savefig call."""
    if cell["cell_type"] != "code":
        raise ValueError("Expected a plotting code cell")
    selected = []
    found_save = False
    for node in ast.parse("".join(cell["source"])).body:
        selected.append(node)
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            fn = node.value.func
            if isinstance(fn, ast.Attribute) and fn.attr == "savefig":
                # The snapshot cell first saves a PNG, then the paper PDF.
                name = node.value.args[0]
                if isinstance(name, ast.Constant) and str(name.value).endswith(".pdf"):
                    found_save = True
                    break
    if not found_save:
        raise ValueError("Original plotting cell has no PDF save boundary")
    with patch.object(plt, "savefig", save_callback):
        exec(
            compile(
                ast.Module(body=selected, type_ignores=[]),
                "original_paper_plot_cell",
                "exec",
            ),
            namespace,
        )


def validate_region_selection(candidates, seed):
    chosen = candidates["chosen_records"]
    if len(chosen) != 3 or chosen[0]["timestep"] != 720:
        raise ValueError("Figure 4 must keep t=720 and have three same-run records")
    times = [item["timestep"] for item in chosen]
    if times != sorted(set(times)):
        raise ValueError("Figure 4 timesteps must be distinct and chronological")
    if candidates["seed"] != seed or len({item["run_id"] for item in chosen}) != 1:
        raise ValueError("Figure 4 panes do not share the representative run")
    if not candidates["provenance"]["single_run_integrity"]:
        raise ValueError("Figure 4 search did not preserve a single controller run")
    for item in chosen:
        if not np.isfinite(item["dtaci_threshold"]) or item["dtaci_threshold"] <= 0:
            raise ValueError("Figure 4 requires finite positive comparison radii")
        if not item["polygons"] or item["polygon_area_from_vertices"] <= 0:
            raise ValueError("Figure 4 requires nonempty visible polygons")
    return chosen


def coverage_plot_inputs(root, representatives, sources):
    """Use the paper notebook's styles with the selected evaluation trajectories."""
    coverage_cells = notebook_cells(
        Path(root) / "notebooks/case-studies/comparison_coverage_single.ipynb", sources
    )
    namespace = plotting_namespace(coverage_cells)
    namespace["sliding_window_coverage"] = complete_centered_windows
    scenarios = {}
    for case, title in SCENARIOS.items():
        values = {}
        for method, result in representatives[case].items():
            if method == "seed":
                continue
            values[method] = dict(result)
            for key in ["covered", "coverage", "expert_weights"]:
                if key in result:
                    values[method][key] = np.asarray(result[key])
        values["summary"] = {"delta": 0.90}
        scenarios[title] = values
    return namespace, scenarios


def coverage_plot_figures(namespace, scenarios):
    """Add SAOCP while preserving the notebook's axes, canvas, and line styles."""
    styles = namespace["METHOD_STYLES"]
    for local, number in [(True, 2), (False, 3)]:
        fn = namespace[
            "plot_local_coverage_grid" if local else "plot_global_coverage_grid"
        ]
        fig, axes = fn(scenarios, styles, COVERAGE_METHODS)
        # The extra method needs a sixth column to retain the original one-row
        # legend and exported figure height. All other legend settings match.
        for legend in list(fig.legends):
            legend.remove()
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.05),
            ncol=len(COVERAGE_METHODS) + 1,
            frameon=False,
        )
        yield f"figure_{number:02d}_{'local' if local else 'global'}_coverage", fig


def render_paper_figures(root, paper_source, output, representatives, sources):
    root, paper_source, output = map(Path, [root, paper_source, output])
    captions = {}
    records = {}
    sources[str(Path(__file__).resolve())] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()

    def save_plot(fig, name, caption, bbox="tight"):
        destination = output / PAPER_MEDIA[name]
        destination.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destination, bbox_inches=bbox)
        fig.savefig(output / "figures" / f"{name}.png", dpi=180, bbox_inches=bbox)
        captions[name] = caption
        records[name] = {
            "media_path": PAPER_MEDIA[name],
            "figure_size_inches": fig.get_size_inches().tolist(),
            "bbox_inches": bbox,
        }
        plt.close(fig)

    # Figure 1 is the original vector artwork, not an approximate redraw.
    artwork = paper_source / PAPER_MEDIA["figure_01_framework"]
    sources[str(artwork)] = hashlib.sha256(artwork.read_bytes()).hexdigest()
    destination = output / PAPER_MEDIA["figure_01_framework"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(artwork, destination)
    import subprocess

    subprocess.run(
        [
            "pdftoppm",
            "-singlefile",
            "-scale-to",
            "2000",
            "-png",
            str(artwork),
            str(output / "figures/figure_01_framework"),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    captions["figure_01_framework"] = (
        "Original vector framework artwork from the paper source, preserved without redrawing."
    )
    records["figure_01_framework"] = {
        "media_path": PAPER_MEDIA["figure_01_framework"],
        "copied_original_artwork": True,
    }

    namespace, scenarios = coverage_plot_inputs(root, representatives, sources)
    styles = namespace["METHOD_STYLES"]
    for name, fig in coverage_plot_figures(namespace, scenarios):
        save_plot(
            fig,
            name,
            "Updated representative-seed results rendered with the original coverage notebook's palette, line widths, axes, canvas size, and legend. Local coverage omits unsupported centered-window endpoints rather than inserting zero observations.",
        )
        records[name]["methods"] = COVERAGE_METHODS.copy()
    for number, case in [(10, "indoor"), (11, "social"), (12, "multirotor")]:
        title = SCENARIOS[case]
        fig, _axes = namespace["plot_expert_weights_for_scenario"](
            title, scenarios[title], styles
        )
        save_plot(
            fig,
            f"figure_{number:02d}_experts_{case}",
            f"Updated expert probabilities for {title}, using the exact expert-weight plotting function and turbo interpolation from the original notebook.",
        )

    # Use the original Figure 4 cell with polygons from ONE chronological run.
    candidate_path = output / "data/region_candidates.json"
    candidates = json.loads(candidate_path.read_text())
    sources[str(candidate_path)] = hashlib.sha256(
        candidate_path.read_bytes()
    ).hexdigest()
    # The search helper emits a stable chosen_records schema.
    seed = representatives["multirotor"]["seed"]
    chosen = validate_region_selection(candidates, seed)
    helper_path = root / "notebooks/case-studies/find_paper_regions.py"
    sources[str(helper_path)] = hashlib.sha256(helper_path.read_bytes()).hexdigest()
    for relative_path, expected_hash in candidates["provenance"][
        "input_sha256"
    ].items():
        if (
            hashlib.sha256((root / relative_path).read_bytes()).hexdigest()
            != expected_hash
        ):
            raise ValueError(
                "Figure 4 candidate search used different experiment inputs"
            )
    controller_params = representatives["multirotor"]["adaptnc"]["method_params"]
    for parameter in ["window_size", "update_period"]:
        if candidates["provenance"][parameter] != controller_params[parameter]:
            raise ValueError("Figure 4 candidate search used different hyperparameters")
    for item in chosen:
        cached_q = representatives["multirotor"]["dtaci"]["prediction_thresholds"][
            item["timestep"]
        ]
        if not np.isclose(item["dtaci_threshold"], cached_q):
            raise ValueError(
                "Figure 4 comparison threshold is from a different rollout"
            )
    cache = (
        root
        / f"notebooks/case-studies/multirotor_experiments/multirotor_comparison_results/residual_cache/residuals_seed_{seed}_T_6000_kcal_10000.npz"
    )
    with np.load(cache) as data:
        residuals = data["stream_residuals"].copy()
    axis_limit = 1.2 * np.max(np.abs(residuals))
    for item in chosen:
        if any(
            np.any(np.abs(poly) > axis_limit)
            for poly in map(np.asarray, item["polygons"])
        ):
            raise ValueError(
                "Selected Figure 4 polygon would be clipped by the original shared axes"
            )
    snapshot_cells = notebook_cells(
        root
        / "notebooks/case-studies/multirotor_experiments/multirotor_experiments_adaptnc.ipynb",
        sources,
    )
    snapshot_namespace = {
        "np": np,
        "plt": plt,
        "ADAPTNC_COLOR": (116 / 255, 12 / 255, 173 / 255, 0.5),
        "DTACI_COLOR": (92 / 255, 184 / 255, 1, 0.5),
        "ADAPTNC_EDGE_COLOR": (116 / 255, 12 / 255, 173 / 255, 1),
        "DTACI_EDGE_COLOR": (92 / 255, 184 / 255, 1, 1),
        "residual_history": residuals,
        "frame_indices": np.array([item["timestep"] for item in chosen]),
        "frame_polygons": [
            [np.asarray(poly) for poly in item["polygons"]] for item in chosen
        ],
        "SELECTED_FRAMES": [item["timestep"] for item in chosen],
        "dtaci_thresholds": np.asarray(
            representatives["multirotor"]["dtaci"]["prediction_thresholds"]
        ),
    }

    def snapshot_save(filename, **kwargs):
        if str(filename).endswith(".pdf"):
            times = [item["timestep"] for item in chosen]
            save_plot(
                plt.gcf(),
                "figure_04_regions",
                f"Illustrative geometry snapshots at t={times}, all from run {chosen[0]['run_id']}. Timesteps were selected for visible finite geometry and do not summarize average performance. Original fills, outlines, marker, shared full-run limits, aspect ratio, figure size, and legend are preserved.",
                bbox=kwargs.get("bbox_inches"),
            )

    snapshot_cell = next(cell for cell in snapshot_cells if cell.get("id") == "region-snapshots")
    execute_plot_cell(snapshot_cell, snapshot_namespace, snapshot_save)
    records["figure_04_regions"].update(
        {
            "seed": seed,
            "timesteps": snapshot_namespace["SELECTED_FRAMES"],
            "run_id": chosen[0]["run_id"],
            "axis_limit": snapshot_namespace["max_abs"],
        }
    )
    (output / "data/region_snapshots.json").write_text(
        json.dumps(chosen, indent=2) + "\n"
    )
    experiment_source = paper_source / "content/60-experiments.tex"
    original = experiment_source.read_text()
    new_times = ",".join(str(item["timestep"]) for item in chosen)
    updated = "".join(
        re.sub(
            r"t\\in\[720,1560,3120\]", lambda _match: "t\\in[" + new_times + "]", line
        )
        if not line.lstrip().startswith("%")
        else line
        for line in original.splitlines(keepends=True)
    )
    (output / "paper_caption_updates.patch").write_text(
        "".join(
            difflib.unified_diff(
                original.splitlines(keepends=True),
                updated.splitlines(keepends=True),
                fromfile="a/content/60-experiments.tex",
                tofile="b/content/60-experiments.tex",
            )
        )
    )

    # The toy notebook's plotting cells are reused, with cached corrected data.
    toy_cells = notebook_cells(root / "notebooks/adapt_nc_toy_example.ipynb", sources)
    with np.load(output / "data/gmm_diagnostics.npz") as data:
        toy = {key: data[key].copy() for key in data.files}
    stream, weights = toy["stream"], toy["weights"]
    time = np.arange(len(stream))
    covered = toy["covered"]
    distributions = [
        multivariate_normal([1, -1.2], [[1.2, 0.6], [0.6, 0.9]]),
        multivariate_normal([-1, 1.2], [[0.8, -0.3], [-0.3, 1.1]]),
    ]
    ns = {
        "np": np,
        "plt": plt,
        "stream": stream,
        "weights": weights,
        "T": len(stream),
        "time": time,
        "mvn_1": distributions[0],
        "mvn_2": distributions[1],
        "mean1": np.array([1, -1.2]),
        "mean2": np.array([-1, 1.2]),
        "delta": 0.90,
        "calibration_size": 200,
        "T_test": len(stream) - 200,
        "time_test": np.arange(len(stream) - 200),
        "quantiles_at_weights": toy["quantiles"][0],
        "quantiles_at_weights_2": toy["quantiles"][1],
        "alpha_star": toy["alpha_star"][0, 200:],
        "alpha_star_2": toy["alpha_star"][1, 200:],
        "covered": covered[0],
        "covered_2": covered[1],
        "covered_adapt": covered[2],
        "PURPLE": "#740cad",
    }
    for name, values in [
        ("coverage", covered[0]),
        ("coverage_2", covered[1]),
        ("coverage_adapt", covered[2]),
    ]:
        ns[name] = np.cumsum(values) / np.arange(1, len(values) + 1)
    ns["w_t_test"] = weights[200:]
    # Cell 5 only constructs a descriptive density grid, not a fitted algorithm.
    exec("".join(toy_cells[5]["source"]), ns)
    # Cell 34 defines a causal trailing local-coverage summary and computes it.
    exec("".join(toy_cells[34]["source"]), ns)
    cell_mapping = {
        6: "figure_06_gmm_stream",
        9: "figure_07_gmm_scores",
        24: "figure_08_gmm_calibration",
        25: "figure_05_gmm_shock",
        35: "figure_09_gmm_coverage",
    }
    for cell_index, name in cell_mapping.items():

        def toy_save(filename, _name=name, **kwargs):
            if Path(filename).name != Path(PAPER_MEDIA[_name]).name:
                raise ValueError(f"Notebook plotting cell changed: {filename}")
            save_plot(
                plt.gcf(),
                _name,
                "Corrected synthetic-run data rendered by the original toy notebook plotting cell, preserving its panel order, palette, smoothing, labels, legends, sizes, and scaling.",
                bbox=kwargs.get("bbox_inches"),
            )

        execute_plot_cell(toy_cells[cell_index], ns, toy_save)
        records[name]["notebook_cell"] = cell_index
    # A human-readable and machine-readable map for direct LaTeX replacement.
    for tex in [
        paper_source / "main.tex",
        *sorted((paper_source / "content").rglob("*.tex")),
    ]:
        text = "\n".join(line.split("%")[0] for line in tex.read_text().splitlines())
        sources[str(tex)] = hashlib.sha256(tex.read_bytes()).hexdigest()
        for options, path in re.findall(
            r"\\includegraphics(?:\[([^]]*)\])?\{([^}]+)\}", text
        ):
            for record in records.values():
                if path == record["media_path"]:
                    record["latex_graphics_options"] = options
                    record["latex_source"] = str(tex.relative_to(paper_source))
    (output / "data/paper_figure_mapping.json").write_text(
        json.dumps(records, indent=2) + "\n"
    )
    return captions
