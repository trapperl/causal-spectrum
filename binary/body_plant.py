"""Single-link simulator for training examples and independent execution."""
import numpy as np

DT = 0.08
SCALE = 4096 / (2*np.pi)


def step(angle, rate, action):
    rate = rate + DT * (9.81*np.sin(angle) - 0.15*rate + 3*action)
    return (angle + rate*DT) % (2*np.pi), rate


def tokens(angle):
    return np.floor(angle*SCALE+0.5).astype(np.int64) % 4096


def examples(seed, size):
    """Randomized resets give two consecutive frames and a motor outcome."""
    rng = np.random.default_rng(seed)
    angle = rng.uniform(0, 2*np.pi, size)
    rate = rng.uniform(-9.9, 9.9, size)
    action = rng.integers(-1, 2, size)
    before = angle - rate*DT
    after, _ = step(angle, rate, action)
    return before, angle, action, after


def knock(rng, side):
    """Stereo impact. Two microphones at different gains, noise in each ear."""
    i = np.arange(128)
    tone = rng.uniform(0.26, 0.42)
    pulse = rng.uniform(70, 115)*np.sin(i*tone)*np.exp(-i/32)
    gain = np.array([1, .33] if side == 1 else [.33, 1])
    return np.rint(pulse[None, :]*gain[:, None]+rng.normal(size=(2,128))*3).astype('i1')
