import numpy as np

DT = 0.1  # integration step


class MultirotorEnvironmentDegradation:
    """
    Multirotor environment with actuator degradation (Wiener process).

    - Motor health Γ ∈ [0, 1]
    - u_eff = Γ ⊙ u_cmd
    - Compatible with original MultirotorEnvironment API
    """

    def __init__(self, initial_state, noisy=True):
        self.state = np.array(initial_state, dtype=float)
        self.noisy = noisy
        self.t = 0

        # Degradation parameters
        self.alpha = 0.0005  # drift
        self.sigma = 0.00025  # diffusion

        # Actuator health
        self.motor_health = np.ones(4, dtype=float)

    # ---------------------------------------------------------
    # Reset
    # ---------------------------------------------------------
    def reset(self, init_state):
        self.state = np.array(init_state, dtype=float)
        self.motor_health[:] = 1.0
        self.t = 0
        return self.state

    def _update_degradation(self):
        if not self.noisy:
            return
        # d_gamma = np.random.choice([-self.alpha * DT, 0], p=[0.1, 0.9])
        # Additive Wiener process (THIS is the correct form)
        dw = np.random.normal(0.0, np.sqrt(DT), size=4)
        d_gamma = (-self.alpha * DT) + self.sigma * dw
        self.motor_health += d_gamma
        self.motor_health = np.clip(self.motor_health, 0.70, 1.0)

    # ---------------------------------------------------------
    # Step dynamics
    # ---------------------------------------------------------
    def step(self, control):
        self._update_degradation()

        # Degraded control
        u_cmd = np.asarray(control, dtype=float)
        u_eff = u_cmd * self.motor_health

        u1, u2, u3, u4 = u_eff

        (
            x,
            x_dot,
            y,
            y_dot,
            z,
            z_dot,
            psi,
            psi_dot,
            theta,
            theta_dot,
            delta,
            delta_dot,
        ) = self.state

        # Translational dynamics
        x_ddot = 9.81 * theta
        y_ddot = -9.81 * delta
        z_ddot = u1 - 9.81

        # Rotational dynamics
        psi_ddot = u4
        theta_ddot = u2
        delta_ddot = u3

        # Euler integration
        x_dot += DT * x_ddot
        y_dot += DT * y_ddot
        z_dot += DT * z_ddot
        psi_dot += DT * psi_ddot
        theta_dot += DT * theta_ddot
        delta_dot += DT * delta_ddot

        x += DT * x_dot
        y += DT * y_dot
        z += DT * z_dot
        psi += DT * psi_dot
        theta += DT * theta_dot
        delta += DT * delta_dot

        psi = (psi + np.pi) % (2 * np.pi) - np.pi
        theta = np.clip(theta, -0.3, 0.3)
        delta = np.clip(delta, -0.3, 0.3)

        self.state = np.array(
            [
                x,
                x_dot,
                y,
                y_dot,
                z,
                z_dot,
                psi,
                psi_dot,
                theta,
                theta_dot,
                delta,
                delta_dot,
            ],
            dtype=float,
        )

        self.t += 1
        return self.state
