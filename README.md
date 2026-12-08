# Conformal Region Designer

Design prediction regions for multivariate residuals with **split conformal prediction** or adapt them over a stream with **online conformal prediction**. In both settings, `delta` is the **target coverage**. For example, `delta=0.90` targets 90% coverage.

![Example prediction regions](example.png)

## Split conformal prediction

Fit the score geometry on one calibration subset and set the coverage threshold on an independent subset. Existing Designer imports and positional arguments work with this interface.

```python
import conformal_region_designer as crd

region = crd.ConformalRegion('kde', 'meanshift', 'ellipse', 0.90)
region.fit(Z_cal_one)
region.conformalize(Z_cal_two)
covered = region.calculate_scores(Z_test) <= 0
```

`from conformal_region_designer.split import ConformalRegion, ConformalRegionTimeSeries` exposes the same classes. For trajectory predictions, `ConformalRegionTimeSeries` fits one shape model per timestep and normalizes each timestep across calibration trajectories. Use `region.plot(ax=ax)` to draw a fitted single-step region.

The default estimator uses a density grid. Choose `de="mckde"` to use AdaptNC’s `MonteCarloHDR`, which samples points from a Gaussian KDE and retains those whose density reaches the `1 - delta` quantile. Either setting can use this estimator. The paper’s Shape-CP comparison uses mean-shift clustering and convex hulls.

## Online conformal prediction

AdaptNC combines a fitted score shape with a DtACI threshold controller. At each round, prepare the prediction before receiving the residual. Evaluate and update against that same prediction once the residual arrives.

```python
from conformal_region_designer.online import AdaptNC

# calibration_data is a list of (features, residual_vector) pairs.
method = AdaptNC(delta=0.90, calibration_data=calibration_data,
                 window_size=125, update_period=40)
for features, residual in stream:
    prediction = method.prepare_prediction(features)
    covered = method.update(features, residual, prediction)
```

AdaptNC refits a convex hull with the shared Monte Carlo estimator and historical weights derived from its threshold experts. A refit first affects the following round. The online package also exposes fixed ACI, DtACI, SF-OGD and SAOCP. Experiment outputs store `prediction_thresholds` and `prediction_volumes` for the region evaluated that round, and `thresholds` and `volumes` for the state after updating.

## Installation

Install the base library from this checkout with `python -m pip install .`. For Monte Carlo HDR and AdaptNC, install the JAX backend with `python -m pip install '.[hdr]'`.

## Reproducing the AdaptNC experiments

In a fresh Python 3.11 or 3.12 environment, install the pinned experiment dependencies, regenerate social-navigation calibration data for the bundled checkpoint, and run the comparisons from the repository root.

```bash
python -m pip install -e . -r notebooks/requirements-adaptnc.txt
python notebooks/case-studies/social_navigation/train_predictor.py --prepare-data-only
bash notebooks/case-studies/run_all_comparison_seeds.sh --delta 0.90
```

The all-case comparison uses 50 seeds, master seed 0, 10,000 calibration observations and 6,000 evaluation rounds. It compares radial Split-CP and Shape-CP against AdaptNC with replay, its no-replay and uniform-window variants, all ten fixed ACI experts, DtACI, SF-OGD and SAOCP. The multi-seed runners use these settings:

| Environment | History window | Shape refit period |
| --- | ---: | ---: |
| Indoor localization | 125 | 40 |
| Multirotor | 25 | 80 |
| Social navigation | 75 | 80 |

The ten ACI and DtACI step sizes range from 0.002 to 1.024 by successive doubling. AdaptNC uses score-memory scale 1. The three pilot seeds (0, 1 and 2) select the window and refit period by minimizing absolute deviation from target coverage, then mean finite prediction volume, then the smaller window and period. Run `run_all_adaptnc_hyperparameter_selection.sh` under `notebooks/case-studies/` to repeat selection, or `run_all_adaptnc_sensitivity.sh` for the separate descriptive sensitivity grid. Single-seed scripts preserve their original demonstration settings.

For a short indoor run:

```bash
cd notebooks/case-studies/indoor_localization
python run_comparison.py --T 100 --k-cal 200 --seed 42 --delta 0.90
```

After generating the evaluation and selection results, run `python notebooks/case-studies/export_paper.py` from the repository root to build the figures, tables and input manifest. See the [comparison notebook](notebooks/case-studies/comparison_seeds_all.ipynb) for the per-method summaries.

When comparing these runs with earlier AdaptNC results, account for three numerical changes. Split calibration now takes the exact finite-sample order statistic. Shape-CP checks membership against the calibrated hull, which can change its reported coverage. AdaptNC’s first prediction volume includes its initial calibrated threshold, consistent with subsequent rounds.
