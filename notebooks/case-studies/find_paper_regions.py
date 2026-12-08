"""Find visually useful AdaptNC region snapshots from one chronological run.

Run from the repository root with ``python notebooks/case-studies/find_paper_regions.py``.
The exported polygons all come from the same seeded controller trajectory.
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon

from conformal_region_designer.online.aci_baselines import ACI_GAMMAS
from conformal_region_designer.online import AdaptNC


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "notebooks/case-studies/multirotor_experiments"
RESULTS = BASE / "multirotor_comparison_results"
SEED = 85062
TIMES = {720, *range(1400, 6000)}
PURPLE = (116 / 255, 12 / 255, 173 / 255)
PURPLE_EDGE = (*PURPLE, 1.0)
BLUE = (92 / 255, 184 / 255, 255 / 255)
BLUE_EDGE = (*BLUE, 1.0)


def vertices_for(shape):
    """Return ordered HSI vertices using the same intersections as plot()."""
    shape._generate_hsi()
    vertices = np.asarray(shape.hs.intersections, dtype=float)
    center = np.mean(vertices, axis=0)
    order = np.argsort(
        np.arctan2(vertices[:, 1] - center[1], vertices[:, 0] - center[0])
    )
    return vertices[order]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--select-existing",
        action="store_true",
        help="rerank saved candidates and render previews without replaying AdaptNC",
    )
    if parser.parse_args().select_existing:
        select_existing_candidates()
        return
    cache_path = (
        RESULTS / "residual_cache" / f"residuals_seed_{SEED}_T_6000_kcal_10000.npz"
    )
    selection_path = (
        BASE
        / "multirotor_hyperparameter_selection_results/hyperparameter_selection.json"
    )
    dtaci_path = RESULTS / f"dtaci_results_seed_{SEED}.json"
    with np.load(cache_path, allow_pickle=False) as data:
        residuals = data["stream_residuals"].copy()
        calibration = data["calibration_residuals"].copy()
    selected = json.loads(selection_path.read_text())["selected"]
    dtaci = json.loads(dtaci_path.read_text())
    if len(residuals) != 6000 or residuals.shape[1] != 2:
        raise ValueError(f"Unexpected residual stream shape: {residuals.shape}")

    np.random.seed(SEED)
    method = AdaptNC(
        delta=0.90,
        gamma_candidates=list(ACI_GAMMAS),
        window_size=selected["window_size"],
        update_period=selected["update_period"],
        calibration_data=[(np.zeros(1), z) for z in calibration],
        bw_factor=1.0,
    )
    records = []
    run_id = f"multirotor_seed_{SEED}_single_chronological_run"
    for t in range(6000):
        prediction = method.prepare_prediction(np.zeros(1))
        if t in TIMES:
            q = float(dtaci["prediction_thresholds"][t])
            volume = float(prediction.volume)
            if t != 720 and (
                not np.isfinite(q) or q <= 0 or not np.isfinite(volume) or volume <= 0
            ):
                method.update(np.zeros(1), residuals[t], prediction)
                continue
            shape_records = []
            for shape in method.current_pcr.shapes:
                try:
                    polygon = vertices_for(shape)
                except (ValueError, RuntimeError):
                    # Infinite/empty regions have no bounded HSI polygon.
                    continue
                if polygon.ndim == 2 and polygon.shape[1] == 2 and len(polygon) >= 3:
                    shape_records.append(polygon.tolist())
            area = float(
                sum(
                    abs(
                        np.sum(
                            np.asarray(poly)[:, 0] * np.roll(np.asarray(poly)[:, 1], -1)
                            - np.asarray(poly)[:, 1]
                            * np.roll(np.asarray(poly)[:, 0], -1)
                        )
                    )
                    / 2
                    for poly in shape_records
                )
            )
            records.append(
                {
                    "t": t,
                    "timestep": t,
                    "run_id": run_id,
                    "period": "baseline"
                    if t == 720
                    else ("middle" if t < 3500 else "late"),
                    "adapt_nc_threshold": float(prediction.threshold)
                    if np.isfinite(prediction.threshold)
                    else None,
                    "adapt_nc_threshold_status": "finite"
                    if np.isfinite(prediction.threshold)
                    else "unbounded",
                    "dtaci_threshold": q if np.isfinite(q) else None,
                    "dtaci_threshold_status": "finite"
                    if np.isfinite(q)
                    else "unbounded",
                    "adapt_nc_volume": volume if np.isfinite(volume) else None,
                    "adapt_nc_volume_status": "finite"
                    if np.isfinite(volume)
                    else "unbounded",
                    "polygon_area_from_vertices": area,
                    "area_to_dtaci_circle_area": area / (np.pi * q * q)
                    if np.isfinite(q) and q > 0
                    else None,
                    "residual": residuals[t].tolist(),
                    "polygons": shape_records,
                    "polygon_count": len(shape_records),
                }
            )
        method.update(np.zeros(1), residuals[t], prediction)

    ranked = sorted(
        [
            r
            for r in records
            if r["t"] != 720
            and r["adapt_nc_volume"] is not None
            and r["adapt_nc_volume"] > 0
            and r["polygon_count"] > 0
            and r["dtaci_threshold"] is not None
            and r["dtaci_threshold"] > 0
        ],
        key=lambda r: (r["polygon_area_from_vertices"], r["adapt_nc_volume"]),
        reverse=True,
    )
    # Recommend a substantive middle and late candidate, while keeping candidates
    # in the JSON so the paper author can choose based on visual comparison.
    recommendations = []
    for period in ("middle", "late"):
        options = [
            r
            for r in ranked
            if (1400 <= r["t"] < 3000 if period == "middle" else r["t"] >= 3000)
        ]
        if options:
            recommendations.append(options[0]["t"])
    for rank, row in enumerate(ranked, start=1):
        row["candidate_rank_by_polygon_area"] = rank
    result = {
        "seed": SEED,
        "provenance": {
            "seed": SEED,
            "case": "multirotor",
            "stream_length": len(residuals),
            "delta": 0.90,
            "window_size": selected["window_size"],
            "update_period": selected["update_period"],
            "gamma_candidates": list(ACI_GAMMAS),
            "bw_factor": 1.0,
            "calibration_source": str(cache_path.relative_to(ROOT)),
            "calibration_key": "calibration_residuals",
            "stream_key": "stream_residuals",
            "dtaci_threshold_source": str(dtaci_path.relative_to(ROOT)),
            "protocol": "one chronological AdaptNC run; prepare prediction before each residual update; zero dummy inputs",
            "single_run_integrity": True,
            "input_sha256": {
                str(cache_path.relative_to(ROOT)): hashlib.sha256(
                    cache_path.read_bytes()
                ).hexdigest(),
                str(selection_path.relative_to(ROOT)): hashlib.sha256(
                    selection_path.read_bytes()
                ).hexdigest(),
                str(dtaci_path.relative_to(ROOT)): hashlib.sha256(
                    dtaci_path.read_bytes()
                ).hexdigest(),
            },
            "geometry": "current_pcr shape HSI intersections, angle-sorted around centroid; no realized target used in geometry",
        },
        "recommended_middle_and_late_times": recommendations,
        "chosen_records": [
            {**r, "timestep": r["t"], "run_id": run_id}
            for r in records
            if r["t"] == 720 or r["t"] in recommendations
        ],
        "candidates": records,
    }
    output = ROOT / "output/paper_update"
    (output / "data").mkdir(parents=True, exist_ok=True)
    (output / "previews").mkdir(parents=True, exist_ok=True)
    (output / "data/region_candidates.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    select_existing_candidates()


def polygon_summary(record):
    points = np.concatenate(
        [np.asarray(polygon, dtype=float) for polygon in record["polygons"]]
    )
    eigenvalues, eigenvectors = np.linalg.eigh(np.cov(points.T))
    major = eigenvectors[:, -1]
    return {
        "max_abs_vertex": float(np.max(np.abs(points))),
        "aspect_ratio": float(eigenvalues[-1] / max(eigenvalues[0], 1e-15)),
        "major_axis_angle_deg": float(np.degrees(np.arctan2(major[1], major[0]))),
    }


def select_existing_candidates():
    """Apply the bounded, moderate-area selection rule to the saved one-run scan."""
    matplotlib.rc_file(
        ROOT / "notebooks/case-studies/matplotlibrc", use_default_template=False
    )
    output = ROOT / "output/paper_update"
    json_path = output / "data/region_candidates.json"
    result = json.loads(json_path.read_text())
    residual_path = (
        BASE
        / "multirotor_comparison_results/residual_cache"
        / f"residuals_seed_{SEED}_T_6000_kcal_10000.npz"
    )
    with np.load(residual_path, allow_pickle=False) as data:
        residuals = data["stream_residuals"]
    max_abs = 1.2 * float(np.max(np.abs(residuals)))
    candidates = result["candidates"]
    by_time = {record["timestep"]: record for record in candidates}

    eligible = []
    for record in candidates:
        area = record["polygon_area_from_vertices"]
        ratio = record["area_to_dtaci_circle_area"]
        q = record["dtaci_threshold"]
        if (
            record["timestep"] < 1400
            or not record["polygons"]
            or record["adapt_nc_volume_status"] != "finite"
            or record["dtaci_threshold_status"] != "finite"
            or q is None
            or q <= 0
            or not 0.015 <= area <= 0.08
            or ratio is None
            or not 0.05 <= ratio <= 0.4
        ):
            continue
        summary = polygon_summary(record)
        circle_extent = q
        if (
            max(summary["max_abs_vertex"], circle_extent, *np.abs(record["residual"]))
            > max_abs
        ):
            continue
        if summary["aspect_ratio"] <= 1.5:
            continue
        record.update(summary)
        eligible.append(record)

    # Six separated time bands show changes across the middle rollout while
    # avoiding near-duplicate adjacent frames.
    bands = [
        (1400, 1650),
        (1650, 1850),
        (1850, 2100),
        (2100, 2350),
        (2350, 2600),
        (2600, 3000),
    ]
    middle = []
    for low, high in bands:
        options = [r for r in eligible if low <= r["timestep"] < high]
        if options:
            middle.append(
                min(
                    options,
                    key=lambda r: (
                        abs(r["polygon_area_from_vertices"] - 0.055),
                        -r["aspect_ratio"],
                    ),
                )
            )
    middle = middle[:6]
    # The main illustration favors an area near 0.06 and ratio near 0.2,
    # with clearly anisotropic geometry and complete containment in the axes.
    middle_main = min(
        [r for r in eligible if 1400 <= r["timestep"] < 3000],
        key=lambda r: abs(r["polygon_area_from_vertices"] - 0.06)
        + abs(r["area_to_dtaci_circle_area"] - 0.2)
        + 0.002 / r["aspect_ratio"],
    )
    late = min(
        [r for r in eligible if r["timestep"] >= 3000],
        key=lambda r: abs(r["polygon_area_from_vertices"] - 0.05)
        + abs(r["area_to_dtaci_circle_area"] - 0.2)
        + 0.002 / r["aspect_ratio"],
    )
    baseline = by_time[720]
    baseline.update(polygon_summary(baseline))
    result["selection_rule"] = {
        "area_range": [0.015, 0.08],
        "area_to_dtaci_circle_area_range": [0.05, 0.4],
        "minimum_pca_aspect_ratio": 1.5,
        "shared_axis_limit": max_abs,
        "both_regions_bounded_and_positive": True,
        "main_candidate_objective": "closest to AdaptNC area 0.06 and area/circle ratio 0.2, with anisotropy preference",
    }
    result["recommended_middle_and_late_times"] = [
        middle_main["timestep"],
        late["timestep"],
    ]
    result["chosen_records"] = [baseline, middle_main, late]
    result["middle_contact_times"] = [r["timestep"] for r in middle]
    # Strip the dense history windows from every saved row; the preview uses
    # only the same current residual that the paper cell plots.
    for record in candidates:
        record.pop("past_residuals", None)
    json_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    render_exact_previews(result, middle)
    print("Recommended times:", result["recommended_middle_and_late_times"])
    print("Middle contact times:", result["middle_contact_times"])
    print("Axis limit:", max_abs)


def render_exact_previews(result, middle):
    output = ROOT / "output/paper_update/previews"
    output.mkdir(parents=True, exist_ok=True)
    max_abs = result["selection_rule"]["shared_axis_limit"]
    chosen = result["chosen_records"]
    records = [*middle, chosen[2]]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5), sharex=True, sharey=True)
    for ax, record in zip(axes.flat, records):
        draw_paper_panel(ax, record, max_abs, with_time=True)
    fig.tight_layout()
    fig.savefig(
        output / "region_candidates_middle_contact.png", dpi=150, bbox_inches="tight"
    )
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), sharey=True)
    for ax, record in zip(axes, chosen):
        draw_paper_panel(ax, record, max_abs, with_time=False)
    axes[0].set_ylabel("Y Residual")
    fig.tight_layout()
    fig.savefig(
        output / "region_candidates_recommended.png", dpi=150, bbox_inches="tight"
    )
    plt.close(fig)


def draw_paper_panel(ax, record, max_abs, with_time):
    ax.grid(True, color="0.85", linewidth=0.8, alpha=0.6)
    q = record["dtaci_threshold"]
    ax.add_patch(
        Circle(
            (0, 0),
            q,
            facecolor=(*BLUE, 0.5),
            edgecolor=BLUE_EDGE,
            alpha=0.25,
            linewidth=4.0,
        )
    )
    for polygon in record["polygons"]:
        ax.add_patch(
            Polygon(
                polygon,
                facecolor=(*PURPLE, 0.5),
                edgecolor=PURPLE_EDGE,
                alpha=0.30,
                linewidth=4.0,
            )
        )
    residual = record["residual"]
    ax.scatter(
        residual[0],
        residual[1],
        color="black",
        s=70,
        marker="x",
        linewidth=2.2,
        zorder=5,
    )
    ax.set_xlim(-max_abs, max_abs)
    ax.set_ylim(-max_abs, max_abs)
    ax.axhline(0, color="0.5", ls="--", alpha=0.4)
    ax.axvline(0, color="0.5", ls="--", alpha=0.4)
    ax.set_xlabel("X Residual")
    ax.set_aspect("equal")
    if with_time:
        ax.set_title(f"t = {record['timestep']}")
    for spine in ax.spines.values():
        spine.set_alpha(0.6)


if __name__ == "__main__":
    main()
