import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull as CHull, HalfspaceIntersection as HSI, QhullError

from ..core import ShapeTemplate
from ..utils.conformal import conformal_threshold


class ConvexHullTemplate(ShapeTemplate):
    def __init__(self) -> None:
        super().__init__()
        self.hull = None
        self.score_margin = 0.0

    def fit_shape(self, X):
        """Fit the convex hull to the data points X, shape (n_samples, n_features)"""
        if X.shape[0] < X.shape[1] + 1:
            raise ValueError(
                "Not enough points to compute a convex hull. "
                f"Need at least {X.shape[1] + 1} points, got {X.shape[0]}."
            )
        self.hull = CHull(X, qhull_options="QJ")
        self.hull.close()  # Free resources
        self.interior_point = np.mean(X, axis=0)
        self.equations = self.hull.equations
        self.hyp_a = self.equations[:, :-1]
        self.hyp_b = self.equations[:, -1]
        self.score_margin = 0.0
        self.hs = None

    def score_points(self, X):
        return np.max(X @ self.hyp_a.T + self.hyp_b, axis=1) - self.score_margin

    def conformalize(self, delta, calibration_data):
        """
        Find the score of the calibration data
        """
        scores = self.score_points(calibration_data)
        self.adjust_shape(conformal_threshold(scores, delta))

    def adjust_shape(self, score_margin):
        self.set_score_margin(self.score_margin + score_margin)

    def set_score_margin(self, score_margin):
        """Set an absolute margin relative to the original fitted hull."""
        self.score_margin = float(score_margin)
        self.hs = None
        self.hull = None

    def volume(self):
        """Compute the volume of the convex hull"""
        if np.isposinf(self.score_margin):
            return np.inf
        if np.isneginf(self.score_margin):
            return 0.0
        if self.hull is None:
            try:
                self._generate_cvxhull()
            except (ValueError, QhullError):
                return 0.0
        return self.hull.volume

    def _generate_hsi(self):
        if not np.isfinite(self.score_margin):
            raise ValueError("No finite polytope for an infinite margin")
        if self.hs is None:
            hyp_b = self.hyp_b - self.score_margin
            if np.max(self.hyp_a @ self.interior_point + hyp_b) >= -1e-9:
                ok, point, _ = self._find_interior_point(self.hyp_a, hyp_b)
                if not ok:
                    raise ValueError("Adjusted halfspaces have no strict interior")
                self.interior_point = point
            self.hs = HSI(np.column_stack((self.hyp_a, hyp_b)), self.interior_point)

    def _generate_cvxhull(self):
        self._generate_hsi()
        self.hull = CHull(self.hs.intersections)
        self.hull.close()

    def plot(self, ax, offset_coords=None, **kwargs):
        """Convert the halfspace equations to a halfspace intersection, and plot the vertices"""
        pltargs = {"color": "black"}
        pltargs.update(kwargs)
        if offset_coords is None:
            offset_coords = np.zeros(self.hyp_a.shape[1])
        if self.hyp_a.shape[1] == 3:
            # Plot the convex hull in 3d
            raise NotImplementedError("3d plotting not implemented yet")
        elif self.hyp_a.shape[1] == 2:
            # Plot the convex hull in 2d
            if self.hs is None:
                self._generate_hsi()
            vertices = self.hs.intersections
            # Sort these vertices to be clockwise
            centroid = np.mean(vertices, axis=0)
            angles = np.arctan2(
                vertices[:, 1] - centroid[1], vertices[:, 0] - centroid[0]
            )
            vertices = vertices[np.argsort(angles)]
            # Add the first vertex to the end to close the polygon
            vertices = np.vstack([vertices, vertices[0]])
            # Plot the vertices
            ax.plot(
                vertices[:, 0] + offset_coords[0],
                vertices[:, 1] + offset_coords[1],
                **pltargs,
            )

    def _find_interior_point(self, hyp_a, hyp_b, tol=1e-9):
        # Maximize a uniform slack t s.t. A x + b <= -t to find a strict interior.
        m, n = hyp_a.shape
        c = np.zeros(n + 1)
        c[-1] = -1.0
        A_ub = np.hstack([hyp_a, np.ones((m, 1))])
        b_ub = -hyp_b
        bounds = [(None, None)] * n + [(0.0, 1.0)]
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not res.success:
            return False, None, None
        t = res.x[-1]
        if t <= tol:
            return False, res.x[:-1], t
        return True, res.x[:-1], t
