import numpy as np

from ..core import ShapeTemplate
from ..utils.conformal import conformal_threshold


class HyperrectangleTemplate(ShapeTemplate):
    def __init__(self) -> None:
        super().__init__()
        self.min = None
        self.max = None

    def fit_shape(self, Z_cal_one):
        """Create a hyperrectangle that encompasses all of the points in X"""
        self.min = np.min(Z_cal_one, axis=0)
        self.max = np.max(Z_cal_one, axis=0)
        width = self.max - self.min
        self.aspect_ratio = np.ones_like(width, dtype=float)
        np.divide(width, width.max(), out=self.aspect_ratio, where=width > 0)

    def score_points(self, X):
        """The score of a point is the distance to the nearest edge of the hyperrectangle"""
        score = np.maximum(X - self.max, self.min - X)*self.aspect_ratio
        return score.max(axis=1)

    def conformalize(self, delta, Z_cal_two):
        """
        Find the score of the calibration data

        Keyword arguments:
        delta -- the desired coverage level
        calibration_data -- the data to be used for calibration
        """
        scores = self.score_points(Z_cal_two)
        self.adjust_shape(conformal_threshold(scores, delta))
        return self.min, self.max

    def adjust_shape(self, score_margin):
        margin = score_margin / self.aspect_ratio
        self.min = self.min - margin
        self.max = self.max + margin

    def volume(self):
        return np.prod(np.maximum(self.max - self.min, 0.0))

    def plot(self, ax, offset_coords=None, **kwargs):
        """
        Plot the hyperrectangle in 2d and 3d
        """
        pltargs = {"color": "black"}
        pltargs.update(kwargs)
        if offset_coords is None:
            offset_coords = np.zeros(len(self.min))
        if len(self.min) == 2:
            ax.plot(
                np.array([self.min[0], self.min[0], self.max[0], self.max[0], self.min[0]])+offset_coords[0],
                np.array([self.min[1], self.max[1], self.max[1], self.min[1], self.min[1]])+offset_coords[1],
                **pltargs
            ) 
        elif len(self.min) == 3:
            ax.plot(
                np.array([self.min[0], self.min[0], self.max[0], self.max[0], self.min[0]])+offset_coords[0],
                np.array([self.min[1], self.max[1], self.max[1], self.min[1], self.min[1]])+offset_coords[1],
                np.array([self.min[2], self.min[2], self.min[2], self.min[2], self.min[2]])+offset_coords[2],
                **pltargs
            )
            ax.plot(
                np.array([self.min[0], self.min[0], self.max[0], self.max[0], self.min[0]])+offset_coords[0],
                np.array([self.min[1], self.max[1], self.max[1], self.min[1], self.min[1]])+offset_coords[1],
                np.array([self.max[2], self.max[2], self.max[2], self.max[2], self.max[2]])+offset_coords[2],
                **pltargs,
            )
            ax.plot(
                np.array([self.min[0], self.min[0]])+offset_coords[0],
                np.array([self.min[1], self.min[1]])+offset_coords[1],
                np.array([self.min[2], self.max[2]])+offset_coords[2],
                **pltargs
            )
            ax.plot(
                np.array([self.min[0], self.min[0]])+offset_coords[0],
                np.array([self.max[1], self.max[1]])+offset_coords[1],
                np.array([self.min[2], self.max[2]])+offset_coords[2],
                **pltargs
            )
            ax.plot(
                np.array([self.max[0], self.max[0]])+offset_coords[0],
                np.array([self.min[1], self.min[1]])+offset_coords[1],
                np.array([self.min[2], self.max[2]])+offset_coords[2],
                **pltargs
            )
            ax.plot(
                np.array([self.max[0], self.max[0]])+offset_coords[0],
                np.array([self.max[1], self.max[1]])+offset_coords[1],
                np.array([self.min[2], self.max[2]])+offset_coords[2],
                **pltargs
            )
        else:
            raise NotImplementedError(
                "Hyperrectangle plotting only implemented for 2d and 3d"
            )
