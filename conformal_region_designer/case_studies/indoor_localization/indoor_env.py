import numpy as np

# ============================================================
# GLOBAL ENVIRONMENT CONSTANTS (single source of truth)
# ============================================================

DT = 0.1

# AP geometry (GLOBAL)
APs = np.array(
    [
        [-5.0, -5.0],
        [5.0, -5.0],
        [5.0, 5.0],
        [-5.0, 5.0],
    ]
)
NUM_AP = APs.shape[0]

# Path loss
P0 = -30.0
PATH_LOSS_EXP = 2.2

# Shadowing
SIGMA_SHADOW = 4.0
RHO_SHADOW = 0.97

# Carrier / Rayleigh fading
FC = 2.4e9
C = 3e8
LAMBDA = C / FC


# ============================================================
# Indoor localization environment
# ============================================================


class IndoorLocalizationEnvironment:
    """
    Indoor 2D localization environment with realistic wireless channel.

    True state (4D):
        [x, y, vx, vy]

    Observation:
        RSSI vector from fixed APs (in dB)
    """

    def __init__(
        self,
        initial_state,
        noisy=True,
        seed=None,
        process_noise_std=0.02,
    ):
        if seed is not None:
            np.random.seed(seed)

        self.state = np.array(initial_state, dtype=float)
        self.noisy = noisy
        self.t = 0

        # Motion
        self.process_noise_std = process_noise_std

        # Geometry / channel parameters (from module scope)
        self.APs = APs
        self.NUM_AP = NUM_AP
        self.P0 = P0
        self.n = PATH_LOSS_EXP

        self.SIGMA_SHADOW = SIGMA_SHADOW
        self.RHO_SHADOW = RHO_SHADOW
        self.shadow = np.zeros(self.NUM_AP)

        self.FC = FC
        self.C = C
        self.LAMBDA = LAMBDA

        # One Rayleigh fader per AP
        self.faders = [self._RayleighFader(dt=DT) for _ in range(self.NUM_AP)]

    # =========================================================
    # Reset
    # =========================================================
    def reset(self, init_state):
        self.state = np.array(init_state, dtype=float)
        self.shadow[:] = 0.0
        self.t = 0

        for f in self.faders:
            f.reset()

        return self.state.copy()

    # =========================================================
    # Rayleigh fading (Jakes / Clarke)
    # =========================================================
    class _RayleighFader:
        def __init__(self, fd=1.0, dt=DT, N=16):
            self.dt = dt
            self.N = N
            self.angles = np.pi * (np.arange(1, N + 1) - 0.5) / N
            self.phi = 2 * np.pi * np.random.rand(N)
            self.t = 0.0
            self.fd = fd

        def reset(self):
            self.phi = 2 * np.pi * np.random.rand(self.N)
            self.t = 0.0

        def step(self):
            self.t += self.dt

            cos_terms = np.cos(
                2 * np.pi * self.fd * np.cos(self.angles) * self.t + self.phi
            )
            sin_terms = np.sin(
                2 * np.pi * self.fd * np.cos(self.angles) * self.t + self.phi
            )

            h_real = np.sqrt(2 / self.N) * np.sum(cos_terms)
            h_imag = np.sqrt(2 / self.N) * np.sum(sin_terms)

            return h_real + 1j * h_imag

    # =========================================================
    # Path loss
    # =========================================================
    def _path_loss(self, pos, ap):
        d = np.linalg.norm(pos - ap)
        d = max(d, 1e-2)
        return self.P0 - 10 * self.n * np.log10(d)

    # =========================================================
    # RSSI observation
    # =========================================================
    def _observe_rssi(self):
        x, y, vx, vy = self.state
        pos = np.array([x, y])

        rssi = np.zeros(self.NUM_AP)

        # Doppler from speed
        v = np.linalg.norm([vx, vy])
        fd = v / self.LAMBDA

        for i, ap in enumerate(self.APs):
            # Rayleigh fading
            self.faders[i].fd = fd
            h = self.faders[i].step()
            rayleigh_db = 10 * np.log10(np.abs(h) ** 2 + 1e-12)

            # Shadowing
            if self.noisy:
                self.shadow[i] = (
                    self.RHO_SHADOW * self.shadow[i]
                    + np.sqrt(1 - self.RHO_SHADOW**2)
                    * np.random.randn()
                    * self.SIGMA_SHADOW
                )

            rssi[i] = self._path_loss(pos, ap) + self.shadow[i] + rayleigh_db

        return rssi

    # =========================================================
    # Step dynamics
    # =========================================================
    def step(self, control):
        """
        control: acceleration input [ax, ay]
        """

        x, y, vx, vy = self.state
        ax, ay = control

        if self.noisy:
            ax += np.random.randn() * self.process_noise_std
            ay += np.random.randn() * self.process_noise_std

        x += DT * vx
        y += DT * vy
        vx += DT * ax
        vy += DT * ay

        self.state = np.array([x, y, vx, vy], dtype=float)
        self.t += 1

        rssi = self._observe_rssi()

        return self.state.copy(), rssi
