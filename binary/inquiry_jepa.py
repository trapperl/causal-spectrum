"""023. A frozen action-conditioned JEPA with a continuous forecast attachment.

A training example is four noisy camera images plus four noisy branch
endpoints. Only the evaluator knows the actual positions. Rebuild the host
with retrain(base, world, model, steps), or save it using JEPA.save. The
compact export contains the first world's readouts, not the neural weights.
"""
from operator import index
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

import glide_model as gm
import glide_scene as env
import glide_vision as vision
from glide_experiment import _count, _distance

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
try:
    import jepa
    if Path(jepa.__file__).resolve() != ROOT/'jepa'/'__init__.py':
        raise ImportError('Expected the JEPA package from this checkout')
    from jepa import train
    from jepa.model import DIM, JEPA
finally:
    sys.path.pop(0)


TRAIN, TEST = 80, 64
ARMS = ('host', 'attached', 'old', 'mismatched', 'symbolic', 'linear', 'nonneural')
GROUPS = dict(endpoint=ARMS, precise=ARMS)
CONTRASTS = {g: [('attached', a) for a in ARMS if a != 'attached'] +
             [('host', 'linear')] for g in GROUPS}
WIDTH = dict(host=DIM+10, attached=DIM+12, old=DIM+12, mismatched=DIM+12,
             linear=10, nonneural=12)


def _roll(step, p, v):
    """For each start, branch into four possible thrusts followed by three coasts."""
    shape = (*p.shape[:-1], 4)
    commands = np.broadcast_to(np.arange(1, 5), shape)
    p, v = (np.broadcast_to(x[..., None, :], (*shape, 2)) for x in (p, v))
    p, v = step(p, v, commands)
    coast = np.zeros(shape, int)
    for _ in range(3):
        p, v = step(p, v, coast)
    return p


def _panel(base, world, held_out):
    """Independent histories. The scoring side retains the end states."""
    import inquiry_scene as scene
    n = len(world['bg'])
    size, part = (TEST, 3010) if held_out else (TRAIN, 3000)
    rng = env.stream(base, part)
    p = rng.uniform(0., 32., (n, size, 2))
    v = rng.uniform(-1., 1., p.shape)
    frames = [p]
    for a in rng.integers(5, size=(3, n, size)):
        p, v = scene.step(world, p, v, a)
        frames.append(p)
    track = np.stack(frames, axis=2).reshape(n, size*4, 2)
    return vision.render(world['bg'], track, env.stream(base, part+1)), p, v


def _training(base, world):
    import inquiry_scene as scene
    history, p, v = _panel(base, world, False)
    end = _roll(lambda *args: scene.step(world, *args), p, v)
    future = vision.render(world['bg'], end.reshape(len(p), -1, 2), env.stream(base, 3002))
    return history, future


def _pool(detector, frames):
    """Subtract the same learned static background for all arms, then 2x2 pool."""
    n = len(frames)
    residual = frames - detector['background'][:, None]
    pooled = residual.reshape(n, -1, 16, 2, 16, 2).sum(axis=(3, 5), dtype=np.float32)
    return pooled.reshape(-1, 4, 256)


def _seed(base):
    return int(env.stream(base, 3020).integers(2**32))


def _train(base, detector, history, future, steps, guard):
    if index(steps) < 1 or history.shape != future.shape or not history.size:
        raise ValueError('Expected positive steps and matched four-way panels')
    x, y = _pool(detector, history), _pool(detector, future)
    host = JEPA(_seed(base))
    rng = env.stream(base, 3021)
    order = np.concatenate([rng.permutation(len(x))
                            for _ in range((steps*train.BATCH+len(x)-1)//len(x))])
    for i in range(steps):
        guard()
        ids = order[i*train.BATCH:(i+1)*train.BATCH]
        target = host.targets(y[ids])
        loss, _, grad = host.loss_grad(x[ids], target)
        if not np.isfinite(loss):
            raise FloatingPointError('Invalid JEPA loss')
        host.update(grad, train.LR, train.EMA)
    return host


def retrain(base, world, model, steps=40, guard=lambda: None):
    """Rebuild the JEPA from the original complete training block only."""
    return _train(base, model['detector'], *_training(base, world), steps, guard)


def _observe(detector, history):
    xy, seen = vision.encode(detector, history)
    n = len(xy)
    xy = xy.reshape(n, -1, 4, 2)
    p = xy[:, :, -1]
    v = gm.wrap(p - xy[:, :, -2])
    return p, v, seen.reshape(n, -1, 4)[:, :, -2:].all(axis=2)


def _views(host, model, history, guard):
    """Build all features from prefix pixels, the four actions and fitted laws."""
    import inquiry_math as laws
    detector = model['detector']
    p, v, ok = _observe(detector, history)
    n, size = ok.shape
    x = _pool(detector, history)
    embedding = np.empty((len(x), 4, DIM), np.float32)
    for start in range(0, len(x), 256):
        guard()
        batch = slice(start, start+256)
        z, _ = host.encode(x[batch])
        embedding[batch] = host.predict(z)[0]
    # Give every readout the same observed state features. Arm 'linear'
    # controls for information already present without the neural host.
    phase = p * (2*np.pi/32)
    state = np.concatenate((np.sin(phase), np.cos(phase), v), axis=-1)
    shared = np.concatenate((np.broadcast_to(state[:, :, None], (n, size, 4, 6)),
                             np.broadcast_to(np.eye(4), (n, size, 4, 4))), axis=-1)
    views = dict(linear=shared,
                 host=np.concatenate((shared, embedding.reshape(n, size, 4, DIM)), axis=-1))
    for arm in ('attached', 'old', 'mismatched'):
        def step(pos, vel, action):
            return laws.move(model, pos, vel, action, method='old' if arm == 'old' else 'symbolic',
                             mismatch=arm == 'mismatched')
        forecast = _roll(step, p, v)
        delta = gm.wrap(forecast - p[:, :, None])
        views[arm] = np.concatenate((views['host'], delta), axis=-1)
        if arm == 'attached':
            direct = forecast
            views['nonneural'] = np.concatenate((shared, delta), axis=-1)
    return p, ok, views, direct


def _heads(host, model, history, future, guard):
    """Same noisy displacement labels and ridge penalty for all six readouts."""
    p, ok, features, _ = _views(host, model, history, guard)
    observed, seen = vision.encode(model['detector'], future)
    n = len(p)
    y = gm.wrap(observed.reshape(n, -1, 4, 2) - p[:, :, None]).reshape(n, -1, 2)
    use = (seen & ok.repeat(4, axis=1))[:, :, None]
    count = use.sum(1, keepdims=True)
    if (count < 2).any():
        raise ValueError('Insufficient visible training branches')
    my = (y * use).sum(1, keepdims=True) / count
    heads = {}
    for name, width in WIDTH.items():
        guard()
        x = features[name].reshape(n, -1, width)
        mx = (x * use).sum(1, keepdims=True) / count
        xc = (x-mx) * use
        xt = xc.swapaxes(1, 2)
        w = np.linalg.solve(xt @ xc + .001*count*np.eye(width), xt @ (y-my))
        heads[name] = w, my - mx @ w
    return heads


def predict(host, model, heads, history, guard=lambda: None):
    """Input is [world,4*starts,32,32]. No held-out targets or labels."""
    p, ok, features, direct = _views(host, model, history, guard)
    result = dict(symbolic=direct)
    for name, (w, b) in heads.items():
        x = features[name].reshape(len(p), -1, WIDTH[name])
        delta = (x @ w + b).reshape(len(p), -1, 4, 2)
        result[name] = (p[:, :, None]+delta) % 32
    if not all(np.isfinite(a).all() for a in result.values()):
        raise FloatingPointError('Nonfinite endpoint prediction')
    return result, ok


def _export(base, host, heads):
    return dict(format='inquiry-jepa-v1', seed=_seed(base), steps=int(host.steps),
                trainable=sum(x.size for x in host.params.values()),
                heads={name: [w[0].tolist(), b[0].tolist()] for name, (w, b) in heads.items()})


def load_heads(export):
    """Restore readouts for block item zero alongside its JEPA and world model."""
    if export.get('format') != 'inquiry-jepa-v1' or set(export['heads']) != set(WIDTH):
        raise ValueError('Invalid head export')
    heads = {}
    for name, width in WIDTH.items():
        w, b = (np.asarray(a, float) for a in export['heads'][name])
        if (w.shape != (width, 2) or b.shape != (1, 2)
                or not np.isfinite(w).all() or not np.isfinite(b).all()):
            raise ValueError('Invalid readout parameters')
        heads[name] = w[None], b[None]
    return heads


def run(base, world, model, guard=lambda: None, *, steps=40):
    """Freeze host and readouts before drawing and scoring fresh trajectories."""
    import inquiry_scene as scene
    guard()
    if len(world['bg']) < 2:
        raise ValueError('Need at least two worlds for the mismatched control')
    history, future = _training(base, world)
    start = perf_counter()
    host = _train(base, model['detector'], history, future, steps, guard)
    heads = _heads(host, model, history, future, guard)
    elapsed = perf_counter() - start
    export = _export(base, host, heads)
    del history, future
    query, p, v = _panel(base, world, True)
    pred, valid = predict(host, model, heads, query, guard)
    truth = _roll(lambda *args: scene.step(world, *args), p, v)
    totals = {}
    for group, radius in [('endpoint', 1.), ('precise', .25)]:
        totals[group] = {a: _count(valid[:, :, None] & (_distance(pred[a], truth) <= radius))
                         for a in GROUPS[group]}
    return totals, export, elapsed
