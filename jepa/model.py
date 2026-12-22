"""Small dense JEPA. Arrays are float32. The EMA teacher is stop-gradient."""
import numpy as np

WIDTH, DIM, ACTIONS = 896, 64, 4
ARMS = ('baseline', 'exact', 'spectral')


def normalize(x):
    length = np.sqrt((x*x).sum(axis=-1, keepdims=True) + 1e-8)
    return x / length, length


def norm_backward(g, unit, length):
    return (g - unit * (unit*g).sum(axis=-1, keepdims=True)) / length


def response_kernel(effects, arm):
    """Unit Frobenius targets on a balanced panel, with the constant removed."""
    if arm == 'exact':
        k = (effects[:, None] == effects[None, :]).all(axis=2).astype(np.float32)
        k /= k.sum(axis=1, keepdims=True)
    elif arm == 'spectral':
        # Columns identify an action and a possible observed response.
        m = np.concatenate((effects > 0, effects < 0), axis=1).astype(np.float32)
        col = m.sum(axis=0)
        if (col == 0).any() or not np.all(np.abs(effects) == 1):
            raise ValueError('Need both observed signs for every action')
        k = ((m / col) @ m.T) / effects.shape[1]
    else:
        raise ValueError(arm)
    k -= 1.0 / len(k)
    if arm == 'spectral':
        eigenvalues, vectors = np.linalg.eigh(k)
        basis = vectors[:, eigenvalues > 1e-5]
        k = basis @ basis.T
    return k / max(float(np.linalg.norm(k)), 1e-8)


def alignment(z, kernel):
    """One minus centered kernel alignment, plus its derivative wrt z."""
    centered = z - z.mean(axis=0, keepdims=True)
    gram = centered @ centered.T
    scale = np.sqrt((gram*gram).sum() + 1e-12)
    gram /= scale
    score = (gram * kernel).sum()
    grad = (2.0 / scale) * ((score * gram - kernel) @ centered)
    return 1.0 - score, grad - grad.mean(axis=0, keepdims=True)


class JEPA:
    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        def weight(*shape):
            return rng.standard_normal(shape, dtype=np.float32) / np.float32(np.sqrt(shape[-2]))
        def zeros(*shape):
            return np.zeros(shape, dtype=np.float32)
        self.params = dict(w=weight(1024, WIDTH), b=zeros(WIDTH),
                           v=weight(WIDTH, DIM), c=zeros(DIM),
                           u=weight(ACTIONS, DIM, DIM), d=zeros(ACTIONS, 1, DIM),
                           q=weight(ACTIONS, DIM, DIM), e=zeros(ACTIONS, 1, DIM))
        self.teacher = {k: self.params[k].copy() for k in ('w', 'b', 'v', 'c')}
        self.m = {k: np.zeros_like(a) for k, a in self.params.items()}
        self.v = {k: np.zeros_like(a) for k, a in self.params.items()}
        self.steps = 0

    def encode(self, history):
        p = self.params
        x = history.reshape(len(history), -1)
        h = np.tanh(x @ p['w'] + p['b'])
        z, length = normalize(h @ p['v'] + p['c'])
        return z, (x, h, length)

    def targets(self, future):
        # Repeating the single future image across four frames is exactly
        # equivalent to summing the teacher's four input weight blocks.
        p = self.teacher
        w = p['w'].reshape(4, 256, WIDTH).sum(axis=0)
        h = np.tanh(future.reshape(-1, 256) @ w + p['b'])
        unit, _ = normalize(h @ p['v'] + p['c'])
        return unit.reshape(*future.shape[:-1], DIM)

    def predict(self, z):
        # One small nonlinear prediction head per intervention.
        p = self.params
        h = np.tanh(z @ p['u'] + p['d'])
        y, length = normalize(h @ p['q'] + p['e'])
        return y.transpose(1, 0, 2), (h, length)

    def loss_grad(self, history, target, kernel=None, strength=0.0):
        p = self.params
        z, (x, h, lz) = self.encode(history)
        pred, (t, lp) = self.predict(z)
        diff = pred - target
        n = len(z) * ACTIONS
        loss = np.sum(diff * diff) / n
        dy = norm_backward((2.0/n) * diff.transpose(1, 0, 2),
                           pred.transpose(1, 0, 2), lp)
        dt = (dy @ p['q'].transpose(0, 2, 1)) * (1 - t*t)
        dz = (dt @ p['u'].transpose(0, 2, 1)).sum(axis=0)
        aux = 0.0
        if kernel is not None:
            aux, da = alignment(z, kernel)
            dz += strength * da
        dr = norm_backward(dz, z, lz)
        dh = (dr @ p['v'].T) * (1 - h*h)
        grad = dict(q=t.transpose(0, 2, 1) @ dy, e=dy.sum(1, keepdims=True),
                    u=z.T @ dt, d=dt.sum(1, keepdims=True),
                    v=h.T @ dr, c=dr.sum(0), w=x.T @ dh, b=dh.sum(0))
        return float(loss), float(aux), grad

    def update(self, grads, lr, ema):
        self.steps += 1
        for k, w in self.params.items():
            g, m, v = grads[k], self.m[k], self.v[k]
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g * g
            w -= lr * (m / (1 - 0.9**self.steps)) / (np.sqrt(v / (1 - 0.999**self.steps)) + 1e-8)
            if k in self.teacher:
                self.teacher[k] *= ema
                self.teacher[k] += (1 - ema) * w

    def save(self, path):
        np.savez(path, **self.params, **{'ema_'+k: a for k, a in self.teacher.items()})

    @classmethod
    def load(cls, path):
        obj = cls(0)
        with np.load(path, allow_pickle=False) as f:
            for prefix, group in [('', obj.params), ('ema_', obj.teacher)]:
                for k, a in group.items():
                    a[:] = f[prefix + k]
        return obj
