# predictor.py
import numpy as np


class TrajectoryPredictor:
    """
    PLM-based RSSI localization + alpha-beta tracking.
    """

    def __init__(
        self,
        dt,
        APs,
        P0,
        path_loss_exp,
        alpha=0.25,
        beta=0.05,
        init_pos=np.array([0.0, 0.0]),
    ):
        self.dt = dt
        self.APs = APs
        self.P0 = P0
        self.n = path_loss_exp

        self.alpha = alpha
        self.beta = beta

        self.x_hat = init_pos.copy()
        self.v_hat = np.zeros(2)

    # --------------------------------------------------
    # Reset predictor state (IMPORTANT for rollouts)
    # --------------------------------------------------
    def reset(self, init_pos=None):
        if init_pos is None:
            self.x_hat[:] = 0.0
        else:
            self.x_hat = init_pos.copy()
        self.v_hat[:] = 0.0

    # --------------------------------------------------
    # One prediction step
    # --------------------------------------------------
    def step(self, rssi):
        # Predict
        x_pred = self.x_hat + self.v_hat * self.dt

        # Measurement update
        x_meas = self._estimate_position(rssi, x_pred)

        # Alpha–beta filter
        residual = x_meas - x_pred
        self.x_hat = x_pred + self.alpha * residual
        self.v_hat = self.v_hat + (self.beta / self.dt) * residual

        return self.x_hat.copy()

    # --------------------------------------------------
    # RSSI → position via Gauss–Newton
    # --------------------------------------------------
    def _estimate_position(self, rssi, x0):
        d_hat = 10 ** ((self.P0 - rssi) / (10 * self.n))

        x = x0.copy()

        for _ in range(10):
            r = np.zeros(len(self.APs))
            J = np.zeros((len(self.APs), 2))

            for i, ap in enumerate(self.APs):
                diff = x - ap
                dist = np.linalg.norm(diff) + 1e-6

                r[i] = dist - d_hat[i]
                J[i] = diff / dist

            W = np.diag(1.0 / (d_hat**2 + 1e-3))
            H = J.T @ W @ J
            g = J.T @ W @ r

            try:
                dx = -np.linalg.solve(H + 1e-3 * np.eye(2), g)
            except np.linalg.LinAlgError:
                break

            dx = np.clip(dx, -0.5, 0.5)
            x += dx

            if np.linalg.norm(dx) < 1e-4:
                break

        return x
