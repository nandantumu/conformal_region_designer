# data_generation.py
import numpy as np

# ============================================================
# Global parameters
# ============================================================

DT = 0.1
SEED = 42

# Area bounds
X_MIN, X_MAX = -6.0, 6.0
Y_MIN, Y_MAX = -6.0, 6.0

# Motion limits (random policy)
MAX_SPEED = 1.0  # m/s
MAX_ACCEL = 0.5  # m/s^2

# Reset interval for random-policy datasets
RESET_INTERVAL = 1000

# Circular motion (DTA-CI stream)
RADIUS = 3.0
OMEGA = 0.2
CENTER = np.array([0.0, 0.0])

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
V_CIRC = RADIUS * OMEGA
FD_CIRC = V_CIRC / LAMBDA

# AP geometry
APs = np.array(
    [
        [-5.0, -5.0],
        [5.0, -5.0],
        [5.0, 5.0],
        [-5.0, 5.0],
    ]
)
NUM_AP = APs.shape[0]


# ============================================================
# Utilities
# ============================================================


def plm_power(pos, ap):
    d = np.linalg.norm(pos - ap)
    d = max(d, 1e-2)
    return P0 - 10 * PATH_LOSS_EXP * np.log10(d)


def enforce_bounds(pos, vel):
    """
    Reflective boundary conditions.
    """
    x, y = pos
    vx, vy = vel

    if x < X_MIN or x > X_MAX:
        vx *= -1
        x = np.clip(x, X_MIN, X_MAX)

    if y < Y_MIN or y > Y_MAX:
        vy *= -1
        y = np.clip(y, Y_MIN, Y_MAX)

    return np.array([x, y]), np.array([vx, vy])


# ============================================================
# Rayleigh fading (Jakes / Clarke)
# ============================================================


class RayleighFader:
    def __init__(self, fd, dt, N=16):
        self.fd = fd
        self.dt = dt
        self.N = N
        self.angles = np.pi * (np.arange(1, N + 1) - 0.5) / N
        self.phi = 2 * np.pi * np.random.rand(N)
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


def generate_rssi(pos, faders, shadow):
    rssi = np.zeros(NUM_AP)

    for i, ap in enumerate(APs):
        h = faders[i].step()
        rayleigh_db = 10 * np.log10(np.abs(h) ** 2 + 1e-12)

        shadow[i] = (
            RHO_SHADOW * shadow[i]
            + np.sqrt(1 - RHO_SHADOW**2) * np.random.randn() * SIGMA_SHADOW
        )

        rssi[i] = plm_power(pos, ap) + shadow[i] + rayleigh_db

    return rssi, shadow


# ============================================================
# Random-motion dataset (train & calibration)
# ============================================================


def _random_motion_rollout(num_steps):
    """
    Generator yielding (rssi, true_xy) for random bounded motion.
    """

    pos = np.array([0.0, 0.0])
    vel = np.random.uniform(-0.5, 0.5, size=2)

    faders = [RayleighFader(FD_CIRC, DT) for _ in range(NUM_AP)]
    shadow = np.zeros(NUM_AP)

    for k in range(num_steps):
        if k % RESET_INTERVAL == 0 and k > 0:
            pos = np.array([0.0, 0.0])
            vel = np.random.uniform(-0.5, 0.5, size=2)
            faders = [RayleighFader(FD_CIRC, DT) for _ in range(NUM_AP)]
            shadow = np.zeros(NUM_AP)

        # Random bounded acceleration
        acc = np.random.uniform(-MAX_ACCEL, MAX_ACCEL, size=2)

        vel = vel + DT * acc
        speed = np.linalg.norm(vel)
        if speed > MAX_SPEED:
            vel = vel / speed * MAX_SPEED

        pos = pos + DT * vel
        pos, vel = enforce_bounds(pos, vel)

        rssi, shadow = generate_rssi(pos, faders, shadow)
        yield rssi, pos


def create_dataset(num_datapoints: int):
    X = np.zeros((num_datapoints, NUM_AP))
    Y = np.zeros((num_datapoints, 2))

    gen = _random_motion_rollout(num_datapoints)

    for i in range(num_datapoints):
        X[i], Y[i] = next(gen)

    return X, Y


def generate_train_dataset(num_rollouts: int, noise: bool = True):
    return create_dataset(num_rollouts)


def generate_calibration_dataset(num_rollouts: int, noise: bool = True):
    return create_dataset(num_rollouts)


# ============================================================
# Circular-motion stream (DTA-CI)
# ============================================================


def generate_calibration_dataset_dtaci(
    num_timesteps: int = 1000,
    noise: bool = True,
    seed: int = 42,
):
    """
    DTA-CI stream with bounded random motion instead of circular motion.
    No resets, persistent channel state.
    """
    np.random.seed(seed)

    # Initial state
    pos = np.array([0.0, 0.0])
    vel = np.random.uniform(-0.3, 0.3, size=2)

    # Channel state (persistent)
    faders = [RayleighFader(FD_CIRC, DT) for _ in range(NUM_AP)]
    shadow = np.zeros(NUM_AP)

    X_stream = np.zeros((num_timesteps, NUM_AP))
    Y_stream = np.zeros((num_timesteps, 2))

    for k in range(num_timesteps):
        # Smooth random acceleration
        acc = np.random.uniform(-MAX_ACCEL, MAX_ACCEL, size=2)

        # Velocity update
        vel = vel + DT * acc
        speed = np.linalg.norm(vel)
        if speed > MAX_SPEED:
            vel = vel / speed * MAX_SPEED

        # Position update
        pos = pos + DT * vel
        pos, vel = enforce_bounds(pos, vel)

        # RSSI generation
        rssi, shadow = generate_rssi(pos, faders, shadow)

        X_stream[k] = rssi
        Y_stream[k] = pos

    return X_stream, Y_stream
