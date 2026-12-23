"""Clean a recording on the computer: recover how the sensor was held, remove gravity and keep only the letter.

The board saves the acceleration minus its first value, so the direction of gravity is not in the data.
But when the hand rotates, gravity moves inside the sensor. With R(t) the rotation since the start and
u the direction of gravity at the start:

    a(t) - a(0) = R(t)^T u - u + movement of the hand

R(t) comes from the gyroscope, and u is the unit vector that explains the accelerations best.
"""
import numpy as np

STEPS, STEP_SECONDS = 20, 0.1
MOUNT = np.array([-1.0, 0.0, 0.0])  # gravity in the sensor with the board flat: -0.98 g in x, measured in the board
TRUST = 2.0  # how much the calculation stays near MOUNT; checked with invented tilts, never with the letters recognized


def cross(w):
    x, y, z = w
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def turn(vector):
    """Rotation matrix of a rotation vector in radians."""
    angle = np.linalg.norm(vector)
    if angle < 1e-12:
        return np.eye(3)
    k = cross(vector / angle)
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def rotations(gyro):
    """Rotation from the sensor to its first position, in the middle of each step. gyro in degrees per second."""
    now, middle = np.eye(3), []
    for w in np.radians(gyro) * STEP_SECONDS:
        middle.append(now @ turn(w / 2))
        now = now @ turn(w)
    return np.array(middle)


def gravity(acceleration, R, rounds=10, trust=TRUST):
    """Direction of gravity at the start. Steps with strong hand movement have less weight."""
    A = R.transpose(0, 2, 1) - np.eye(3)
    weight = np.ones(len(A))
    for _ in range(rounds):
        M = np.einsum("t,tki,tkj->ij", weight, A, A)
        b = np.einsum("t,tki,tk->i", weight, A, acceleration)
        M, b = M + trust * np.eye(3), b + trust * MOUNT
        if np.linalg.norm(b) < 1e-9:  # the movement does not show the direction of gravity
            error = np.linalg.norm(A @ MOUNT - acceleration, axis=1)
            return MOUNT.copy(), float(np.sqrt((error ** 2).mean()))
        values, vectors = np.linalg.eigh(M)
        c = vectors.T @ b
        # Least squares with |u| = 1: (M + s I) u = b. The length decreases with s.
        length = lambda s: np.sum((c / (values + s)) ** 2)
        low, high = -values[0] + 1e-12, -values[0] + np.linalg.norm(b) + 1e-9
        for _ in range(80):
            s = (low + high) / 2
            low, high = (s, high) if length(s) > 1 else (low, s)
        u = vectors @ (c / (values + high))
        u /= np.linalg.norm(u)
        error = np.linalg.norm(A @ u - acceleration, axis=1)
        weight = 1 / (error + 0.05)
    return u, float(np.sqrt((error ** 2).mean()))


def upright(movement):
    """The same movement as if the board had started flat, without gravity: movement of the hand and rotation."""
    signals = movement.reshape(STEPS, 6).astype(float)
    R = rotations(signals[:, 3:] * 100)
    u, _ = gravity(signals[:, :3], R)
    axis = np.cross(u, MOUNT)
    size = np.linalg.norm(axis)
    if size > 1e-9:
        level = turn(axis / size * np.arctan2(size, u @ MOUNT))
    else:  # already flat, or exactly upside down
        level = np.eye(3) if u @ MOUNT > 0 else turn(np.array([0, np.pi, 0]))
    hand = np.einsum("tij,tj->ti", R, signals[:, :3] + u) - u
    rotation = np.einsum("tij,tj->ti", R, signals[:, 3:])
    return np.hstack([hand @ level.T, rotation @ level.T]).ravel()


def letter_only(movement, threshold=0.2):
    """Keep the main block of rotation, without taking or releasing the sensor, and stretch it to 20 steps."""
    signals = movement.reshape(STEPS, 6)
    size = np.linalg.norm(signals[:, 3:], axis=1)
    if size.max() == 0:
        return movement.copy()
    blocks = []
    for i in np.flatnonzero(size > threshold * size.max()):
        if blocks and i - blocks[-1][1] <= 2:
            blocks[-1][1] = i
        else:
            blocks.append([i, i])
    first, last = max(blocks, key=lambda block: (size[block[0]:block[1] + 1] ** 2).sum())
    places = np.linspace(max(0, first - 1), min(STEPS - 1, last + 1), STEPS)
    return np.stack([np.interp(places, np.arange(STEPS), signals[:, k]) for k in range(6)], axis=1).ravel()


def damage(movement, rng):
    """Spoil a clean movement: another tilt, another moment, and movements of taking and releasing the sensor."""
    signals = movement.reshape(STEPS, 6)
    length = rng.integers(9, 19)
    first = rng.integers(0, STEPS - length + 1)
    places = np.linspace(0, STEPS - 1, length)
    spoiled = np.zeros((STEPS, 6))
    spoiled[first:first + length] = np.stack([np.interp(places, np.arange(STEPS), signals[:, k]) for k in range(6)], axis=1)
    limit = np.abs(signals).max(0)
    for free, near in ((np.arange(first), first), (np.arange(first + length, STEPS), first + length - 1)):
        if len(free) and rng.random() < 0.4:
            bump = np.exp(-0.5 * ((free - rng.choice(free)) / rng.uniform(0.6, 1.5)) ** 2)
            spoiled[free] += bump[:, None] * rng.normal(size=6) * limit * 0.5
    tilt = turn(rng.normal(size=3) * np.radians(12))  # the error that remains after upright()
    spoiled = np.hstack([spoiled[:, :3] @ tilt.T, spoiled[:, 3:] @ tilt.T])
    return (spoiled * rng.uniform(0.8, 1.2) + rng.normal(size=spoiled.shape) * 0.02).ravel()


def train_cleaner(clean_movements, rng, neurons=96, rounds=1500, batch=64, rate=2e-3, examples=6000):
    """A network that receives spoiled movements and learns to return the clean ones. It never sees the letter names."""
    scale = max(clean_movements.std(), 1e-6)
    source = rng.integers(0, len(clean_movements), examples)
    spoiled = np.array([damage(clean_movements[i], rng) for i in source]) / scale
    goal = clean_movements[source] / scale
    p = [rng.normal(0, np.sqrt(2 / 120), (120, neurons)), np.zeros(neurons), rng.normal(0, np.sqrt(1 / neurons), (neurons, 120)), np.zeros(120)]
    m, v = [np.zeros_like(x) for x in p], [np.zeros_like(x) for x in p]
    for n in range(1, rounds + 1):
        chosen = rng.integers(0, examples, batch)
        x, target = spoiled[chosen], goal[chosen]
        hidden = np.maximum(0, x @ p[0] + p[1])
        error = (hidden @ p[2] + p[3] - target) / batch
        back = (error @ p[2].T) * (hidden > 0)
        for k, change in enumerate((x.T @ back, back.sum(0), hidden.T @ error, error.sum(0))):
            m[k] = 0.9 * m[k] + 0.1 * change
            v[k] = 0.999 * v[k] + 0.001 * change ** 2
            p[k] -= rate * (m[k] / (1 - 0.9 ** n)) / (np.sqrt(v[k] / (1 - 0.999 ** n)) + 1e-8)
    return {"scale": scale, "p": p}


def clean_with_network(model, X):
    a, b, c, d = model["p"]
    return (np.maximum(0, X / model["scale"] @ a + b) @ c + d) * model["scale"]
