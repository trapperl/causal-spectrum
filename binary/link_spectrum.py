"""Integer interventions and action selection on a two-link mechanism.
All quantities at the interface are integers. Rates in units per frame.
"""
import numpy as np

from effect_rows import EffectTable

TICK = 1 << 20
HALF = TICK // 2
MENU = np.arange(-20, 21, dtype=np.int64)
HORIZON = 128


def wrap(q):
    return (q + HALF) % TICK - HALF


def error(state, target):
    d = state-target
    d[..., :2] = wrap(d[..., :2])
    return d


def terminal(states):
    q, r, v, w = states[:, -1].T
    f, g = states[:, :, 2], states[:, :, 3]
    fast = (np.maximum.reduce((abs(f), abs(g), abs(f+g))) > 79000).any(1)
    return (wrap(q)**2 + wrap(q+r)**2 + 80*(v*v+(v+w)**2) + fast*(1 << 50))


def swing(bench, seed=471):
    """Collect ordered pulse sequences from a reset. Search proposals are
    integer mutations. This is a supplied trajectory search, not a learned law.
    """
    rng = np.random.Generator(np.random.PCG64(seed))
    n, k = 1536, 80
    code = rng.integers(-19, 20, (n, 16))
    history = []
    for step in range(56):
        if step:
            code = best[rng.integers(k, size=n)]
            width = max(1, 14 - step//2)
            delta = rng.integers(-width, width+1, code.shape)
            delta[rng.integers(8, size=code.shape) >= (3 if step < 12 else 1)] = 0
            code = np.clip(code + delta, -19, 19)
            code[:k] = best
        words = np.repeat(code, 8, axis=1)
        outcomes = bench(words)
        loss = terminal(outcomes)
        rank = loss.argsort(kind='stable')
        # Deduplicate identical trajectories before allocating more queries.
        _, keep = np.unique(code[rank], axis=0, return_index=True)
        best = code[rank[np.sort(keep)[:k]]]
        history.append(int(loss[rank[0]]))
    current = np.repeat(best[:1], 8, axis=1)
    # Enumerate one-command substitutions, keeping the best measured route.
    for _ in range(18):
        words = np.repeat(current, HORIZON*8+1, axis=0)
        words[:-1] += np.vstack([np.eye(HORIZON, dtype=np.int64)*a
                                 for a in (-8,8,-4,4,-2,2,-1,1)])
        words = np.clip(words, -20, 20)
        loss = terminal(bench(words))
        current = words[[loss.argmin()]]
        history.append(int(loss.min()))
        if history[-1] == history[-2]:
            break
    return current[0], history


# Scale for the integer maps from relative state and one motor step to tick change.
Q = 1 << 14
K = 1 << 23
OFFSETS = np.array([4096, 4096, 1024, 1024, 8], dtype=np.int64)


def quotient(pulses):
    """Preserve the complete joint change for each finite control question."""
    book = EffectTable(tuple(range(10)))
    for t, row in enumerate(pulses.tolist()):
        for a, response in enumerate(row):
            book.add(t, a, tuple(response))
    book.freeze()
    predictions = np.array([[book.row(h, j)[0][0] for j in range(10)]
                            for h in book.representatives()], dtype=np.int64)
    observed = predictions[[book.label(i) for i in range(len(pulses))]]
    if not np.array_equal(observed, pulses):
        raise AssertionError("response class substitution changed a measured effect")
    return observed, book.audit()


def feedback(pulses, path, penalty=300000):
    """Finite-pulse additive response model and integer cost backup.

    Ten matched interventions per reset. The linear superposition of those
    measured effects for off-panel states is a supplied approximation.
    No weight optimization, automatic differentiation or backpropagation.
    """
    observed, audit = quotient(pulses)
    scale = 2*OFFSETS[None, :, None]
    maps = ((observed[:, 1::2]-observed[:, ::2])*Q + scale//2)//scale
    # Dynamic programming for a supplied quadratic regulation cost. Eliminate
    # the scalar motor using completion of the square, then round to the grid.
    # Python integer intermediates preserve products in the backward sweep.
    unit = 1 << 18
    costs = np.diag(np.array([4, 2, 64, 32, 0], dtype=object))*unit
    value = costs.copy()
    gains = []
    for i in reversed(range(len(maps)+120)):
        j = min(i, len(maps)-1)
        effect = np.zeros((5,6), dtype=object)
        effect[:4, :4] = maps[j, :4].T.astype(object)
        effect[:4, 5] = maps[j, 4].astype(object)
        effect[4, 4] = Q
        if i == len(path)-2:
            effect[:4, 4] = (Q*error(path[-1], np.zeros(4, dtype=np.int64))).astype(object)
        block = effect.T @ value @ effect
        price = block[5,5] + penalty*unit*Q*Q
        cross = block[:5,5]
        gain = (-K*cross + price//2)//price
        if i < len(maps):
            gains.append(gain.tolist())
        joint = block[:5,:5] - (np.outer(cross,cross)+price//2)//price
        value = costs + (joint+Q*Q//2)//(Q*Q)
    gains = np.array(gains[::-1], dtype=np.int64)
    if max(map(abs, gains.ravel().tolist())) > 1 << 40:
        raise OverflowError('gain range')
    return maps, gains, audit


class Policy:
    def __init__(self, words, path, pulses, penalty=300000):
        self.maps, self.gains, self.audit = feedback(pulses, path, penalty)
        self.ref = np.vstack([path[:-1], np.zeros(4, dtype=np.int64)])
        self.words = np.r_[words, 0]

    def command(self, state, t):
        i = min(t, HORIZON)
        d = error(state, self.ref[i])
        g = self.gains[i]
        change = (d @ g[:4]+g[4]+K//2)//K
        return np.clip(self.words[i]+change, -20, 20)

    def forecast(self, state, command, t):
        i = min(t, HORIZON)
        x = np.column_stack([error(state, self.ref[i]), command-self.words[i]])
        z = self.ref[min(i+1,HORIZON)] + (x @ self.maps[i]+Q//2)//Q
        z[:, :2] = wrap(z[:, :2])
        return z


def markers(images):
    """Supplied contrast for the existing red and mint instrument markers."""
    if images.dtype != np.uint8 or images.shape[1:] != (64,64,3):
        raise ValueError("expected uint8 image batch")
    flat = images.reshape(-1,3)
    contrast = flat[:,0].astype(np.int16) - flat[:,1]
    at = np.flatnonzero(abs(contrast)>16)
    group = (at//4096)*2+(contrast[at]<0)
    weight = abs(contrast[at]).astype(np.int64)-16
    sums = np.zeros((len(images)*2,3), dtype=np.int64)
    np.add.at(sums, group, np.stack((weight, (at%64)*weight, (at//64%64)*weight),axis=1))
    if np.any(sums[:,0]==0):
        raise ValueError("missing color marker")
    coords = ((sums[:,1:]*4096 + sums[:,:1]//2)//sums[:,:1]).reshape(-1,2,2)
    coords[:,1] -= coords[:,0]
    return coords


class View:
    def __init__(self, images, labels):
        raw = markers(images)
        self.zero = (raw.sum(axis=0)+len(images)//2)//len(images)
        self.samples = []
        for i in range(2):
            order = labels[:,i].argsort()
            if not np.array_equal(labels[order,i], np.arange(512)*2048):
                raise ValueError("requires 512 equally spaced anchors")
            self.samples.append(raw[order,i]-self.zero[i])

    def observe(self, images):
        xy = markers(images) - self.zero
        result = []
        for i, samples in enumerate(self.samples):
            nearest = (xy[:,i] @ samples.T).argmax(axis=1)
            chord = samples[(nearest+1)%512] - samples[nearest-1]
            dot = ((xy[:,i]-samples[nearest])*chord).sum(1)
            norm = (chord*chord).sum(1)
            result.append(nearest*2048 + (dot*4096 + norm//2)//norm)
        return wrap(np.stack([result[0],result[1]-result[0]],axis=1))


class Stream:
    def __init__(self, policy, camera, ear, n):
        self.policy, self.view, self.ear = policy, camera, ear
        self.predicted = np.zeros((n,4), dtype=np.int64)
        self.visible = np.zeros(n, dtype=bool)
        self.t = 0

    def act(self, images, seeing, wave):
        state = self.predicted.copy()
        if self.t:
            pulse = self.ear.predict(wave)
            state[:,:2] += pulse
            state[:,2:] += pulse
        if seeing.any():
            angles = self.view.observe(images)
            residual = wrap(angles-state[seeing,:2])
            state[seeing,:2] = angles
            if self.t:
                prior = self.visible[seeing]
                scale = np.where(abs(residual)>900,7,2) * prior[:,None]
                state[seeing,2:] += (scale*residual+4)//8
        self.visible = seeing.copy()
        u = self.policy.command(state, self.t)
        self.predicted = self.policy.forecast(state, u, self.t)
        self.t += 1
        return u
