"""
This file contains an implementation of the overall orchestrator that creates regions.

"""

from copy import deepcopy
from typing import Union
import numpy as np
from time import perf_counter as time

from .core import Clustering, DensityEstimator, ShapeTemplate
from .utils.conformal import conformal_threshold


class ConformalRegion:
    def __init__(
        self,
        de: Union[DensityEstimator, str] = "kde",
        cl: Union[Clustering, str] = "meanshift",
        st: Union[type[ShapeTemplate], str] = "hyperrectangle",
        delta=0.95,
    ) -> None:
        if isinstance(de, str):
            if de == "kde":
                from .density_estimation import KDE

                de = KDE()
            elif de == "mckde":
                from .density_estimation import MonteCarloHDR

                de = MonteCarloHDR()
            else:
                raise ValueError(f"Unknown density estimator {de}")
        self.de = de
        if isinstance(cl, str):
            if cl == "meanshift":
                from .clustering import MeanShiftClustering

                cl = MeanShiftClustering()
            else:
                raise ValueError(f"Unknown clustering algorithm {cl}")
        self.cl = cl
        if isinstance(st, str):
            if st == "hyperrectangle":
                from .shapes import HyperrectangleTemplate

                st = HyperrectangleTemplate
            elif st == "convexhull":
                from .shapes import ConvexHullTemplate

                st = ConvexHullTemplate
            elif st == "ellipse":
                from .shapes import EllipsoidTemplate

                st = EllipsoidTemplate
            else:
                raise ValueError(f"Unknown shape template {st}")
        self.st = st
        if not 0 < delta < 1:
            raise ValueError("delta must be a target coverage between 0 and 1")
        self.delta = delta

    def fit(self, Z_cal_one: np.ndarray, verbose: bool = False, *, sample_weight=None):
        de_start = time()
        if sample_weight is None:
            self.de.fit(Z_cal_one, self.delta)
        else:
            self.de.fit(Z_cal_one, self.delta, sample_weight=sample_weight)
        de_fit_end = time()
        if verbose:
            print("Generating density points")
        self.density_points = self.de.generate_points(self.delta)
        de_end = time()
        if verbose:
            print("Fitting Clusters")
        self.cl.fit(self.density_points)
        cl_fit_end = time()
        self.clusters = self.cl.generate_clustered_points(self.density_points)
        cl_end = time()
        if verbose:
            print("Fitting Shapes")
        self.shapes = [self.st() for _ in self.clusters]
        for shape, cluster in zip(self.shapes, self.clusters):
            shape.fit_shape(cluster)
        self._calibration_base = None
        st_end = time()
        if len(self.shapes) == 1:
            self.normalizing_constant = np.ones(1)
        else:
            scores = np.array([shape.score_points(Z_cal_one) for shape in self.shapes])
            self.normalizing_constant = 1 / (
                1e-8
                + np.quantile(scores, self.delta, axis=1, method="higher")
                - np.min(scores, axis=1)
            )

        score_end = time()
        self.de_time = de_end - de_start
        self.de_fit_time = de_fit_end - de_start
        self.density_generate_time = de_end - de_fit_end
        self.cl_time = cl_end - de_end
        self.cluster_fit_time = cl_fit_end - de_end
        self.cluster_generate_time = cl_end - cl_fit_end
        self.st_time = st_end - cl_end
        self.shape_fit_time = st_end - cl_end
        self.score_time = score_end - st_end
        self.score_normalization_time = score_end - st_end
        self.fit_input_points = int(Z_cal_one.shape[0])
        self.fit_density_points_count = int(self.density_points.shape[0])
        self.fit_cluster_count = int(len(self.clusters))
        self.fit_shape_count = int(len(self.shapes))

    def _restore_fitted_shapes(self):
        # An infinite calibration margin cannot be undone by subtraction.
        # Recalibrate against the original fit for every held-out split.
        if self._calibration_base is None:
            self._calibration_base = deepcopy(self.shapes)
        else:
            self.shapes = deepcopy(self._calibration_base)

    def conformalize(self, Z_cal_two: np.ndarray, debug=False):
        start_time = time()
        self._restore_fitted_shapes()
        target_score = conformal_threshold(self.calculate_scores(Z_cal_two), self.delta)
        self.target_score = target_score
        if debug:
            print(f"Target score: {target_score}")
        self.adjust_shapes(target_score)
        end_time = time()
        self.conformalize_time = end_time - start_time

    def print_times(self):
        """Print the times for each step of the process"""
        print(f"DE time             : {self.de_time}")
        print(f"CL time             : {self.cl_time}")
        print(f"ST time             : {self.st_time}")
        print(f"Score time          : {self.score_time}")
        try:
            print(f"Conformalize time   : {self.conformalize_time}")
            print(
                f"Total time          : {self.de_time + self.cl_time + self.st_time + self.score_time + self.conformalize_time}"
            )
        except:  # noqa: E722
            print(
                f"Total time          : {self.de_time + self.cl_time + self.st_time + self.score_time}"
            )

    def adjust_shapes(self, target_score: float):
        for i, shape in enumerate(self.shapes):
            shape.adjust_shape(target_score / self.normalizing_constant[i])

    def calculate_scores(self, Z_test: np.ndarray):
        scores = np.zeros((len(self.shapes), Z_test.shape[0]))
        for i, shape in enumerate(self.shapes):
            scores[i] = shape.score_points(Z_test) * self.normalizing_constant[i]
        return np.min(scores, axis=0)

    def volume(self):
        return np.sum([shape.volume() for shape in self.shapes])

    def plot(self, ax, offset_coords=None, **kwargs):
        """
        Plot the shapes in 2d and 3d
        """
        pltargs = {"color": "black"}
        pltargs.update(kwargs)
        if offset_coords is None:
            offset_coords = np.zeros(self.density_points.shape[1])
        for shape in self.shapes:
            shape.plot(ax, offset_coords, **pltargs)


class ConformalRegionTimeSeries(ConformalRegion):
    """
    This class is a wrapper around ConformalRegion that handles time series data.
    It does so by fitting a ConformalRegion to each timestep of the data, and then
    using a normalizing constant over each of the timesteps to achieve timeseries regions
    """

    def __init__(
        self,
        timesteps: int,
        de: Union[DensityEstimator, str] = "kde",
        cl: Union[Clustering, str] = "meanshift",
        st: Union[type[ShapeTemplate], str] = "hyperrectangle",
        delta=0.95,
    ) -> None:
        self.cregions = [
            ConformalRegion(de, cl, st, delta) for _ in range(timesteps)
        ]
        self.timesteps = timesteps
        self.delta = delta

    def fit(self, Z_cal_one: np.ndarray, verbose: bool = False, *, sample_weight=None):
        for i, cregion in enumerate(self.cregions):
            if verbose:
                print(f"Fitting timestep {i}")
            cregion.fit(
                Z_cal_one[:, i].reshape(Z_cal_one.shape[0], -1),
                verbose=verbose,
                sample_weight=sample_weight,
            )
        scores = np.zeros((Z_cal_one.shape[0], self.timesteps))
        for i, cregion in enumerate(self.cregions):
            scores[:, i] = cregion.calculate_scores(
                Z_cal_one[:, i].reshape(Z_cal_one.shape[0], -1)
            )
        self.time_normalizing_constant = 1 / (
            1e-8
            + np.quantile(scores, self.delta, axis=0)
            - np.min(scores, axis=0)
        )

    def conformalize(self, Z_cal_two: np.ndarray, debug=False):
        for region in self.cregions:
            region._restore_fitted_shapes()
        target_score = conformal_threshold(self.calculate_scores(Z_cal_two), self.delta)
        self.target_score = target_score
        if debug:
            print(f"Target score: {target_score}")
        for i, cregion in enumerate(self.cregions):
            cregion.adjust_shapes(target_score / self.time_normalizing_constant[i])

    def calculate_scores(self, Z_test: np.ndarray):
        scores = np.zeros((Z_test.shape[0], self.timesteps))
        for i, cregion in enumerate(self.cregions):
            scores[:, i] = (
                cregion.calculate_scores(Z_test[:, i].reshape(Z_test.shape[0], -1))
                * self.time_normalizing_constant[i]
            )
        return np.max(scores, axis=1)

    def volume(self):
        return np.sum([cregion.volume() for cregion in self.cregions])

    def plot(self, ax, offset_coords=None, **kwargs):
        for region in self.cregions:
            region.plot(ax, offset_coords, **kwargs)

    @property
    def shapes(self):
        import itertools

        return list(
            itertools.chain.from_iterable([cregion.shapes for cregion in self.cregions])
        )
