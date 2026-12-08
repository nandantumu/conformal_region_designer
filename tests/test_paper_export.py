"""Guard publication metrics against time alignment and conditioning mistakes."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def exporter():
    path = (
        Path(__file__).resolve().parents[1] / "notebooks/case-studies/export_paper.py"
    )
    spec = importlib.util.spec_from_file_location("paper_export", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_geometry_is_prediction_time_and_volume_conditions_are_distinct(exporter):
    result = {
        "covered": [True, False, True, True],
        "prediction_volumes": [2.0, 10.0, np.inf, 4.0],
        "prediction_thresholds": [1.0, 2.0, np.inf, 3.0],
        # Deliberately different post-update geometry must never be paired
        # with the current prediction's coverage event.
        "volumes": [100.0, 100.0, 100.0, 100.0],
        "thresholds": [0.0, 0.0, 0.0, 0.0],
        "runtime": 1.0,
        "step_mean_ms": 250.0,
    }
    metrics = exporter.trajectory_metrics(result, window=2)
    assert metrics["global_coverage_pct"] == 75.0
    assert metrics["finite_volume"] == pytest.approx(16.0 / 3)
    assert metrics["finite_covered_volume"] == 3.0
    assert metrics["vacuous_pct"] == 25.0
    assert metrics["mean_local_coverage_pct"] == pytest.approx(200.0 / 3)


def test_complete_local_windows_do_not_invent_boundary_undercoverage(exporter):
    np.testing.assert_allclose(exporter.rolling(np.ones(200), 100), np.ones(101))


def test_aggregation_weights_seeds_equally_and_retains_undefined_metrics(exporter):
    summary = exporter.aggregate([{"volume": 2.0}, {"volume": 10.0}])
    assert summary["volume"] == {"mean": 6.0, "std": 4.0, "n": 2}
    undefined = exporter.aggregate([{"volume": np.nan}, {"volume": 10.0}])
    assert np.isnan(undefined["volume"]["mean"])


def test_json_exports_do_not_emit_nonstandard_nan_or_infinity(exporter, tmp_path):
    path = tmp_path / "metrics.json"
    exporter.write_json(path, {"x": np.array([np.inf, np.nan, 1.0])})
    assert json.loads(path.read_text()) == {"x": [None, None, 1.0]}


def test_repository_matplotlibrc_has_precedence_over_user_style(exporter):
    import matplotlib

    with matplotlib.rc_context():
        paths = exporter.configure_matplotlib()
        assert paths[-1] == exporter.ROOT / "notebooks/case-studies/matplotlibrc"
        assert matplotlib.rcParams["font.family"] == ["NewComputerModern10", "DejaVu Serif"]
        assert matplotlib.rcParams["font.size"] == 11
        assert matplotlib.rcParams["mathtext.fontset"] == "cm"


def test_explicit_matplotlibrc_is_honored(exporter, tmp_path):
    import matplotlib

    path = tmp_path / "matplotlibrc"
    path.write_text("font.family: DejaVu Sans\nfont.size: 13\n")
    with matplotlib.rc_context():
        exporter.configure_matplotlib(path)
        assert matplotlib.rcParams["font.family"] == ["DejaVu Sans"]
        assert matplotlib.rcParams["font.size"] == 13


def test_figure_four_rejects_mixing_controller_runs():
    from conformal_region_designer.utils.paper_figures import validate_region_selection

    selection = {
        "seed": 85062,
        "provenance": {"single_run_integrity": True},
        "chosen_records": [
            {
                "timestep": t,
                "run_id": "same_run",
                "dtaci_threshold": 0.4,
                "polygon_area_from_vertices": 0.02,
                "polygons": [[[0, 0], [0.1, 0], [0, 0.2]]],
            }
            for t in [720, 1600, 3200]
        ],
    }
    assert len(validate_region_selection(selection, 85062)) == 3
    selection["chosen_records"][2]["run_id"] = "different_run"
    with pytest.raises(ValueError, match="do not share"):
        validate_region_selection(selection, 85062)


def test_original_notebook_palette_and_canvas_are_preserved(exporter):
    import matplotlib.pyplot as plt
    from conformal_region_designer.utils.paper_figures import (
        notebook_cells,
        plotting_namespace,
    )

    path = exporter.ROOT / "notebooks/case-studies/comparison_coverage_single.ipynb"
    namespace = plotting_namespace(notebook_cells(path, {}))
    styles = namespace["METHOD_STYLES"]
    assert styles["adaptnc"]["color"] == "#740cad"
    np.testing.assert_allclose(
        styles["adaptnc_noreplay"]["color"], np.array([234, 141, 255]) / 255
    )
    np.testing.assert_allclose(styles["dtaci"]["color"], np.array([92, 184, 255]) / 255)
    results = {"summary": {"delta": 0.83}, "adaptnc": {"coverage": np.full(200, 0.9)}}
    fig, axes = namespace["plot_global_coverage_grid"](
        {
            name: results
            for name in [
                "Indoor Localization",
                "Social Navigation",
                "Multirotor Degradation",
            ]
        },
        styles,
        ["adaptnc"],
    )
    np.testing.assert_allclose(fig.get_size_inches(), [12, 3])
    np.testing.assert_allclose(axes[0].get_ylim(), [-0.1, 1.1])
    assert axes[0].lines[0].get_linewidth() == 2.0
    np.testing.assert_allclose(axes[0].lines[-1].get_ydata(), [0.83, 0.83])
    plt.close(fig)
