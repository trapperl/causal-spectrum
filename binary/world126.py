"""126. A hidden binary field on a torus. All data generation and scoring use NumPy."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

import scope_flow


N, GRAINS, STEPS = 12, 36, 8
SPLITS = dict(smoke=15600126, train=17600126, validation=19600126,
              familiar=22600000, regional=22600001)
POLICIES = ('none', 'random', 'coverage', 'active')


def _hidden(rng, batch, regional):
    """Random length scales. Withhold worlds where the pairing changes by region."""
    z = rng.standard_normal((batch, N, N))
    scale = rng.integers(1, 6, size=(batch, 1, 1))
    for i in range(5):
        smooth = 2*z+sum(np.roll(z, d, axis=a) for d in (-1, 1) for a in (1, 2))
        z = np.where(i < scale, smooth/6, z)
    sign = z > np.median(z, axis=(1, 2), keepdims=True)
    flip = rng.integers(2, size=(batch, 1, 1)).astype(bool)
    if regional:
        axis = rng.integers(2, size=(batch, 1, 1))
        offset = rng.integers(N, size=(batch, 1, 1))
        y, x = np.indices((N, N))
        flip = flip ^ ((np.where(axis, y, x)+offset) % N < N//2)
    # Each label is also observable as the direction of an isolated test grain.
    return np.stack((sign, sign ^ flip), axis=-1).astype('u1')


def step(x, labels, bit):
    """Scorer only. Independent of the learned graph used to forecast."""
    axis = 2-bit
    plus = labels[..., bit] == 1
    a, b = x & plus, x & ~plus
    inc = np.roll(a, 1, axis)+np.roll(b, -1, axis)
    entered = (x == 0) & (inc == 1)
    left = (a & np.roll(entered, -1, axis)) | (b & np.roll(entered, 1, axis))
    return (x-left+entered).astype('u1')


@lru_cache(maxsize=1)
def tables():
    graph = scope_flow.design.frozen()
    return tuple(scope_flow._compile(graph, b) for b in range(2))


def predict(x, links, bit):
    """Apply graph 110 using estimated links and capped proposal counts."""
    axis = 2-bit
    right = links[..., bit] == 1
    counts = np.roll(x*right, 1, axis)+np.roll(x*~right, -1, axis)
    def target(v):
        return np.where(right, np.roll(v, -1, axis), np.roll(v, 1, axis))
    code = ((3*x+counts)*3+target(x))*3+target(counts)
    return tables()[bit][code]


def _panels(rng, batch, count):
    keys = rng.random((batch, count, N*N))
    sites = np.argpartition(keys, GRAINS-1, axis=2)[:, :, :GRAINS]
    x = np.zeros(keys.shape, 'u1')
    np.put_along_axis(x, sites, 1, axis=2)
    return x.reshape(batch, count, N, N)


def readable(x, bit):
    """At least one empty destination with no rival possible at that site.

    On the binary torus the only other possible sender is two steps away.
    Arrival or nonarrival at that private site identifies the direction.
    """
    a = -1-bit
    def clear(d):
        return (np.roll(x, d, a) == 0) & (np.roll(x, 2*d, a) == 0)
    return (x == 1) & (clear(1) | clear(-1))


@dataclass(frozen=True)
class Episode:
    context: np.ndarray
    panels: np.ndarray
    labels: np.ndarray
    start: np.ndarray
    commands: np.ndarray


def episode(split, index, batch):
    """Separate random streams by experiment split and minibatch index."""
    rng = np.random.default_rng([SPLITS[split], index])
    labels = _hidden(rng, batch, split == 'regional')
    inputs = _panels(rng, batch, 4)
    features = np.zeros((batch, N, N, 12), 'u1')
    for j in range(4):
        x = inputs[:, j]
        features[..., 2*j] = x
        features[..., 2*j+1] = step(x, labels, j//2)
    candidates = _panels(rng, batch, 8)
    start = _panels(rng, batch, 1)[:, 0]
    cmds = rng.integers(2, size=(batch, STEPS), dtype='u1')
    return Episode(features, candidates, labels, start, cmds)


def choose(context, panels, probability):
    """Use only public evidence and model beliefs, never the true map or replies."""
    if probability.shape != (*context.shape[:3], 2):
        raise ValueError('Expected two route predictions per cell')
    if not np.isfinite(probability).all() or probability.min() < 0 or probability.max() > 1:
        raise ValueError('Expected probabilities')
    coverage, active = [], []
    for bit in (0, 1):
        known = readable(context[..., 4*bit], bit) | readable(context[..., 4*bit+2], bit)
        measured = readable(panels[:, 4*bit:4*bit+4], bit) & ~known[:, None]
        p = probability[..., bit]
        coverage.append(measured.sum((2, 3)))
        active.append((measured*(p*(1.-p))[:, None]).sum((2, 3), dtype=np.float64))
    return dict(coverage=np.concatenate(coverage, axis=1).argmax(1),
                active=np.concatenate(active, axis=1).argmax(1))


def random_choice(split, index, batch):
    return np.random.default_rng([SPLITS[split], index, 126901]).integers(8, size=batch)


def reveal(e, choice):
    """One reset and one selected command per world. Do not open other panels."""
    if choice.dtype.kind not in 'iu' or choice.shape != (len(e.context),) or not ((0 <= choice) & (choice < 8)).all():
        raise ValueError('Expected one question per world')
    features = e.context.copy()
    for b in (0, 1):
        idx = np.flatnonzero(choice//4 == b)
        x = e.panels[idx, choice[idx]]
        features[idx, :, :, 8+2*b] = x
        features[idx, :, :, 9+2*b] = step(x, e.labels[idx], b)
    return features


def training(split, index, batch):
    e = episode(split, index, batch)
    choice = random_choice(split, index, batch)
    data = reveal(e, choice)
    # A balanced mixture teaches the same network to infer before and after.
    data[::2, :, :, 8:] = 0
    return data, e.labels


def _command(fn, x, labels, bits):
    out = np.empty_like(x)
    for b in (0, 1):
        which = bits == b
        out[which] = fn(x[which], labels[which], b)
    return out


def score(e, p):
    """Freeze a point map and run two one-step counterfactuals and an 8-step path."""
    if p.shape != e.labels.shape:
        raise ValueError('Expected two route predictions per cell')
    if not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise ValueError('Invalid probability')
    labels = e.labels
    maps = (p >= .5).astype('u1')
    y, guess = e.start, e.start
    exact = np.ones(len(y), bool)
    for bits in e.commands.T:
        y = _command(step, y, labels, bits)
        guess = _command(predict, guess, maps, bits)
        exact &= (guess == y).all((1, 2))
    truth = np.stack([step(e.start, labels, b) for b in (0, 1)])
    pred = np.stack([predict(e.start, maps, b) for b in (0, 1)])
    hit = ((pred != e.start) & (truth == pred)).sum((0, 2, 3))
    union = ((truth != e.start) | (pred != e.start)).sum((0, 2, 3))
    return dict(links=(maps == labels).mean((1, 2, 3)),
                brier=np.square(p.astype(float)-labels).mean((1, 2, 3)),
                both=(truth == pred).all((0, 2, 3)).astype(float),
                motion=hit/np.maximum(1, union), path=exact.astype(float),
                endpoint=(guess == y).mean((1, 2)))


def plan(start, links, goal):
    """Search the 16 four-command words. Lowest Hamming distance, first on ties."""
    batch = len(start)
    boards, maps = start, links
    for k in range(4):
        boards = np.stack([predict(boards, maps, b) for b in (0, 1)], axis=1).reshape(-1, N, N)
        if k != 3:
            maps = np.repeat(maps, 2, axis=0)
    possible = boards.reshape(batch, 16, N, N)
    word = (possible != goal[:, None]).sum((2, 3)).argmin(1)
    return word, possible[np.arange(batch), word]


def execute(x, labels, commands):
    for bit in commands.T:
        x = _command(step, x, labels, bit)
    return x


def planning(e, p):
    goal = execute(e.start, e.labels, e.commands[:, :4])
    words, predicted = plan(e.start, (p >= .5).astype('u1'), goal)
    chosen = (words[:, None] >> np.arange(3, -1, -1)) & 1
    actual = execute(e.start, e.labels, chosen)
    return dict(goals=(actual == goal).all((1, 2)).astype(float),
                forecast=(predicted == actual).all((1, 2)).astype(float))
