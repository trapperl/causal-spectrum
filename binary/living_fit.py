"""059. Continuous exploration and nonlinear identification from sensor history."""
import numpy as np

import free_fit as ff


DT = .02
STEPS = 1600


def excite(seed, n=STEPS):
    """Persistently exciting random holds, in quantized units of motor torque."""
    rng = np.random.default_rng(seed)
    pulse = rng.choice([-5., -3., 3., 5.], size=n)
    return np.repeat(pulse, rng.integers(3, 14, size=n))[:n]


def command(raw, observed):
    """Quantized motor torque with measured rate feedback."""
    v, w = np.moveaxis(np.asarray(observed)[..., 2:4], -1, 0)
    other = np.maximum(abs(w), abs(v+w))
    blend = np.clip(np.maximum((abs(v)-4.)/3., (other-8.)/5.), 0., 1.)
    request = (1.-blend)*raw-blend*np.clip(2.*v-w, -5., 5.)
    return np.clip(np.rint(request*4.)/4., -5., 5.)


def pairs(states, commands):
    states, commands = np.asarray(states, float), np.asarray(commands, float)
    if (commands.ndim != 1 or states.shape != (len(commands)+1, 4)
            or not np.isfinite(states).all() or not np.isfinite(commands).all()):
        raise ValueError('Expected finite consecutive observations and actual motor commands')
    return np.column_stack([states[:-1], commands]), np.diff(states[:, 2:], axis=0)/DT


def _backward(x, y, cut=4.):
    """Eliminate low-evidence columns, updating the inverse Gram matrix at each step."""
    n, m = x.shape
    inv = np.linalg.inv(x.T@x + 1.e-9*np.eye(m))
    w = inv@(x.T@y)
    err = y-x@w
    variance = (err@err)/(n-m)
    mask = np.ones(m, dtype=bool)
    for _ in range(m):
        loss = w**2/np.maximum(inv.diagonal(), 1.e-18)
        loss[~mask] = np.inf
        j = np.argmin(loss)
        if loss[j] >= cut**2*variance:
            break
        mask[j] = False
        col = inv[:, j].copy()
        w -= col*(w[j]/col[j])
        inv -= np.outer(col, col)/col[j]
    return mask


def fit(states, commands):
    """Fit one rational Fourier acceleration model from a contiguous sequence."""
    z, y = pairs(states, commands)
    if len(z) < 128:
        raise ValueError('Need at least 128 transitions')
    x, c = ff.design(z)
    bank = ff._dense(x, c, y)
    pred = ff._predict(bank, x, c)
    full = bank[np.square(pred-y).sum((1, 2)).argmin()]
    yscaled = y*(1.+full.factor*c[:, full.index, None])
    mask = np.column_stack([_backward(x, col) for col in yscaled.T])
    return ff._fit_basis(x, c, y, full.index, mask)


def diagnostics(law, states, commands):
    z, y = pairs(states, commands)
    err = law(z)-y
    rms = np.sqrt((err*err).mean(axis=0))
    ref = np.sqrt((y*y).mean(axis=0))
    return dict(samples=len(commands), rmse=rms.tolist(),
                relative_rmse=(rms/np.maximum(ref, 1.e-10)).tolist(),
                terms=int(np.count_nonzero(law.weights)), harmonic=int(law.index))
