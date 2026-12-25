"""Learn frame-to-frame changes and plan on a circular grid. No plant access."""
import numpy as np

TURN = 4096
HALF = TURN // 2
STRIDE = 16
DV = 8
LIMIT = 512
N = TURN // STRIDE
M = 2 * LIMIT // DV + 1
ACTIONS = np.arange(-1, 2)
SWEEPS = 120


def wrap(delta):
    return (delta + HALF) % TURN - HALF


def _mean(keys, values, count):
    sums = np.zeros(count, dtype=np.int64)
    np.add.at(sums, keys, values)
    n = np.bincount(keys, minlength=count)
    if n.min() == 0:
        raise ValueError("Training data must cover the grid")
    return (sums + n//2) // n


def fit(before, now, action, after):
    """Fit a circular position × motor table plus a speed residual, in Q8."""
    speed = wrap(now - before)
    change = (wrap(after - now) - speed) * 256
    pose_keys = 3 * (((now + STRIDE//2) // STRIDE) % N) + action + 1
    speed_keys = np.clip((speed + LIMIT + DV//2) // DV, 0, M-1)
    residual = np.zeros(M, dtype=np.int64)
    for _ in range(4):
        base = _mean(pose_keys, change - residual[speed_keys], 3*N)
        residual = _mean(speed_keys, change - base[pose_keys], M)
    return dict(base=base.tolist(), residual=residual.tolist())


def predict(model, pose, speed, action):
    """Return the next pose token and difference between consecutive poses."""
    index = 3 * (pose // STRIDE) + action + 1
    r = pose % STRIDE
    col = np.clip(speed + LIMIT, 0, 2*LIMIT - 1)
    j, t = divmod(col, DV)
    base, residual = model['base'], model['residual']
    total = ((STRIDE-r) * base[index] + r * base[(index+3) % (3*N)]
             + 2 * ((DV-t)*residual[j] + t*residual[j+1]))
    new = speed + (total + 2048) // 4096
    return (pose + new) % TURN, new


def arrays(model):
    return {key: np.asarray(model[key], dtype=np.int64) for key in ('base', 'residual')}


def _terms(model, pose, speed, action, goal):
    p, v = predict(model, pose, speed, action)
    # Outside the grid, use the value at the closest speed.
    col = np.clip(v + LIMIT, 0, 2*LIMIT-1)
    j = p//STRIDE*M + col//DV
    k = (j + M) % (N*M)
    r, t = p % STRIDE, col % DV
    # Prefer a short trip to the goal, then penalize jitter and motor use.
    cost = (np.minimum(1024, (wrap(p-goal)**2 + 6*v**2)//64)
            + 3*abs(action))
    return j, k, r, t, cost


def _backup(values, terms):
    j, k, r, t, cost = terms
    left = (DV-t)*values[j] + t*values[j+1]
    right = (DV-t)*values[k] + t*values[k+1]
    return cost + (((STRIDE-r)*left + r*right) * 63 + 4096)//8192


def plan(model, goal=0):
    """Discounted value iteration using the fitted transition model only."""
    p, v = np.meshgrid(np.arange(0, TURN, STRIDE), np.arange(-LIMIT, LIMIT+1, DV),
                       indexing='ij')
    terms = _terms(model, p.reshape(-1,1), v.reshape(-1,1), ACTIONS, goal)
    value = np.zeros(N*M, dtype=np.int64)
    for _ in range(SWEEPS):
        value = _backup(value, terms).min(axis=1)
    return value


def choose(model, value, pose, speed, goal=0):
    terms = _terms(model, np.asarray(pose)[..., None], np.asarray(speed)[..., None],
                   ACTIONS, goal)
    return _backup(value, terms).argmin(axis=-1) - 1


def ear(samples):
    """Return a feature of a stereo waveform. Silence gives no evidence."""
    left, right = np.sum(np.asarray(samples, dtype='i8')**2, axis=1)
    if abs(left-right)*3 < left+right or left+right == 0:
        return None
    return int(left > right)


def fit_audio(sounds, delta):
    """Associate microphone energy order with observed changes in speed."""
    keys = np.array([ear(wave) for wave in sounds])
    return _mean(keys, delta, 2).tolist()


def hear(effects, samples):
    side = ear(samples)
    return 0 if side is None else effects[side]
