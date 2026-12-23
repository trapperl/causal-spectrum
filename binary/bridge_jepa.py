"""011. Attach a learned next-state model to the repository's frozen JEPA.

Each block trains one spectral encoder. The state decoder sees only training
layouts. All forecast lookups use its hard predictions from the four frames.
Only the renderer and the decoder audit need current lamp labels at test time.
"""
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # python binary/bridge_run.py
    sys.path.insert(0, str(ROOT))

from jepa import train, world
from jepa.evaluate import ridge
from jepa.model import DIM, JEPA, response_kernel


CONDITIONS = {'visible': 1., 'dim': 0.25, 'hidden': 0.}
WIDTHS = dict(host=DIM+4, attached=DIM+8, mismatched=DIM+8, decoded=8)
METHODS = ('host', 'attached', 'mismatched', 'bare', 'decoded')
BITS = 1 << np.arange(4, dtype=np.int64)
RUNS = ROOT / 'runs'


def _signs(masks):
    return np.where(masks[..., None] & BITS, 1., -1.)


def _pack(scores):
    if not np.isfinite(scores).all():
        raise FloatingPointError('Nonfinite readout')
    return ((scores > 0) * BITS).sum(axis=-1)


def _train(seed, steps, guard):
    """Mirror jepa.train.train_job's spectral updates without writing checkpoints."""
    model = JEPA(seed)
    rng = np.random.default_rng(seed + 10000)
    layouts = world.split_layouts()['train']
    for _ in range(steps):
        guard()
        history, future = world.train_batch(rng, layouts, train.BATCH)
        target = model.targets(future)
        kernel = response_kernel(world.observed_effects(history, future), 'spectral')
        loss, aux, grad = model.loss_grad(history, target, kernel, train.STRENGTH)
        if not np.isfinite(loss + aux):
            raise FloatingPointError('Nonfinite JEPA training loss')
        model.update(grad, train.LR, train.EMA)
    return model


def _rng(base, part):
    return np.random.default_rng([89711, base, part])


def _render(layouts, rng):
    """All sixteen states per scene, with lamp zero in the least significant bit."""
    textures, times = world.nuisance(rng, len(layouts))
    signs = _signs(np.arange(16)).astype(np.float32)
    return world.render(layouts.repeat(16, axis=0), textures.repeat(16, axis=0),
                        times.repeat(16, axis=0), np.tile(signs, (len(layouts), 1)))


def _encode(model, history, guard):
    z = np.empty((len(history), DIM), np.float32)
    for i in range(0, len(z), 256):
        guard()
        z[i:i+256] = model.encode(history[i:i+256])[0]
    return z


def _decoder(model, layouts, base, guard):
    histories, futures = _render(layouts, _rng(base, 1))
    # The calibration targets are observed signs from the four JEPA interventions.
    return ridge(_encode(model, histories, guard), world.observed_effects(histories, futures))


def _images(model, histories, contexts, scenes, gain, guard):
    """Cache one encoding per possible rendered history before sampling scenes."""
    neutral = histories[:, -1:, :]
    if not gain:
        # Encode one neutral history per scene, without consulting any lamp bits.
        blank = np.repeat(neutral[::16], 4, axis=1)
        return _encode(model, blank, guard)[scenes]
    if gain != 1.:
        histories = neutral + np.float32(gain)*(histories-neutral)
    cache = _encode(model, histories, guard).reshape(-1, 16, DIM)
    return cache[scenes, contexts & 15]


def _ridge(features, target):
    """Batched version of jepa.evaluate.ridge with an unpenalized intercept."""
    x = features.astype(np.float64, copy=False)
    mx, my = x.mean(axis=-2, keepdims=True), target.mean(axis=-2, keepdims=True)
    xc = x - mx
    xt = xc.swapaxes(-2, -1)
    gram = xt @ xc + .001 * x.shape[-2] * np.eye(x.shape[-1])
    weights = np.linalg.solve(gram, xt @ (target-my))
    return weights, my - mx @ weights


def _views(z, switches, decoder, lookup):
    """The only runtime inputs are frozen pixel embeddings and visible controls."""
    w, b = decoder
    decoded = _pack(z @ w + b)
    bare, other = lookup(decoded + 16*switches)
    controls = _signs(switches)
    host = np.concatenate((z, controls), axis=-1)
    return decoded, bare, dict(host=host,
        attached=np.concatenate((host, _signs(bare)), axis=-1),
        mismatched=np.concatenate((host, _signs(other)), axis=-1),
        decoded=np.concatenate((_signs(decoded), controls), axis=-1))


def _batch(z, switches, decoder, tables, start):
    # Pair each world with the next one, wrapping around the full block.
    world_ids = np.arange(start, start+len(z))[:, None, None]
    buttons = np.arange(4)[None, :, None]
    def lookup(index):
        return (tables[world_ids, buttons, index],
                tables[(world_ids+1) % len(tables), buttons, index])
    return _views(z, switches, decoder, lookup)


def _heads(z, switches, labels, decoder, tables, guard):
    heads = {name: [] for name in WIDTHS}
    for start in range(0, len(z), 16):
        guard()
        sl = slice(start, start+16)
        _, _, views = _batch(z[sl], switches[sl], decoder, tables, start)
        target = _signs(labels[sl])
        for name, features in views.items():
            heads[name].append(_ridge(features, target))
    return {name: tuple(np.concatenate(seq, axis=0) for seq in zip(*chunks))
            for name, chunks in heads.items()}


def _apply(z, switches, decoder, tables, heads, guard):
    out = {name: np.empty(switches.shape, np.int64) for name in METHODS}
    states = np.empty_like(out['host'])
    for start in range(0, len(z), 16):
        guard()
        sl = slice(start, start+16)
        states[sl], out['bare'][sl], views = _batch(z[sl], switches[sl], decoder, tables, start)
        for name, (w, b) in heads.items():
            out[name][sl] = _pack(views[name] @ w[sl] + b[sl])
    return out, states


def _integer(x, shape, limit):
    x = np.asarray(x)
    if (x.shape != shape or x.dtype.kind not in 'iu' or not x.size
            or x.min() < 0 or x.max() >= limit):
        raise ValueError(f'Expected integers below {limit} with shape {shape}')
    return x.astype(np.int64, copy=False)


def run(base, train, labels, query, tables, steps, guard=lambda: None, *, export=None):
    """Train on (world, button, sample) arrays, then evaluate three matched cues.

    Both train and query encode lamps + 16*switches. The labels are observed
    next lamps for train only. Tables give forecasts for all 256 contexts.
    Train and query lengths may differ. No held-out next states are accepted.
    """
    start = perf_counter()
    guard()
    if (not isinstance(steps, (int, np.integer)) or steps < 1 or np.ndim(train) != 3
            or np.ndim(query) != 3 or len(train) < 2):
        raise ValueError('Expected positive steps and at least two worlds')
    n = len(train)
    train = _integer(train, (n, 4, train.shape[-1]), 256)
    labels = _integer(labels, train.shape, 16)
    query = _integer(query, (n, 4, query.shape[-1]), 256)
    tables = _integer(tables, (n, 4, 256), 16)
    seed = int(_rng(base, 0).integers(2**32))
    model = _train(seed, steps, guard)
    trained = perf_counter()
    layouts = world.split_layouts()
    decoder = _decoder(model, layouts['train'], base, guard)
    histories = _render(layouts['train'], _rng(base, 2))[0]
    scenes = _rng(base, 3).integers(len(layouts['train']), size=train.shape)
    z = _images(model, histories, train, scenes, 1., guard)
    heads = _heads(z, train >> 4, labels, decoder, tables, guard)
    del z, histories
    if export is not None:
        guard()
        _save(export, model, decoder, heads, tables, seed)

    histories = _render(layouts['test'], _rng(base, 4))[0]
    scenes = _rng(base, 5).integers(len(layouts['test']), size=query.shape)
    info = dict(seed=seed, steps=model.steps, trainable=sum(p.size for p in model.params.values()),
                decoder={})
    predictions = {}
    for condition, gain in CONDITIONS.items():
        z = _images(model, histories, query, scenes, gain, guard)
        predictions[condition], states = _apply(z, query >> 4, decoder, tables, heads, guard)
        correct = int((states == (query & 15)).sum())
        info['decoder'][condition] = dict(correct=correct, total=int(query.size))
    guard()
    return predictions, info, dict(jepa=trained-start, heads=perf_counter()-trained)


def _local(path):
    path = Path(path).absolute()
    if (not path.is_relative_to(RUNS) or path.suffix != '.npz' or
            '..' in path.parts or path.resolve() != path):
        raise ValueError('Use a local .npz file below runs/ without symlinks')
    return path


def _save(path, model, decoder, heads, tables, seed):
    """Export world zero. Table one is its mismatched-model control only."""
    path = _local(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = dict(model.params, **{'ema_'+k: v for k, v in model.teacher.items()})
    arrays.update(version=1, seed=seed, steps=model.steps, tables=tables[:2],
                  decoder_w=decoder[0], decoder_b=decoder[1])
    for name, (w, b) in heads.items():
        arrays[name+'_w'], arrays[name+'_b'] = w[0], b[0]
    tmp = NamedTemporaryFile(dir=path.parent, prefix='.jepa-', delete=False)
    try:
        with tmp:
            np.savez(tmp, allow_pickle=False, **arrays)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def load(path):
    """Restore the frozen first-world attachment without training or pickle."""
    with np.load(_local(path), allow_pickle=False) as data:
        def array(key, shape):
            a = data[key]
            if a.shape != shape or a.dtype.kind != 'f' or not np.isfinite(a).all():
                raise ValueError(f'Invalid saved array {key}')
            return a
        if _integer(data['version'], (), 2).item() != 1:
            raise ValueError('Unknown JEPA attachment format')
        seed = _integer(data['seed'], (), 2**32).item()
        model = JEPA(0)
        model.steps = _integer(data['steps'], (), 2**31).item()
        for prefix, group in (('', model.params), ('ema_', model.teacher)):
            for name, value in group.items():
                value[:] = array(prefix+name, value.shape)
        decoder = array('decoder_w', (DIM, 4)), array('decoder_b', (4,))
        heads = {k: (array(k+'_w', (4, width, 4)), array(k+'_b', (4, 1, 4)))
                 for k, width in WIDTHS.items()}
        tables = _integer(data['tables'], (2, 4, 256), 16)
    return dict(seed=seed, model=model, decoder=decoder, heads=heads, tables=tables)


def predict(bundle, history, switches, button):
    """Infer from a batch of (B,4,256) pixel histories and supplied controls.

    The returned 'state' is the decoded current lamp mask. Each other key
    gives one method's predicted next lamp mask. No state labels are needed.
    """
    history = np.asarray(history, np.float32)
    if (history.ndim != 3 or history.shape[1:] != (4, 256)
            or not len(history) or not np.isfinite(history).all()):
        raise ValueError('Expected nonempty, finite (B,4,256) histories')
    shape = (len(history),)
    switches = _integer(np.broadcast_to(switches, shape), shape, 16)
    button = _integer(np.broadcast_to(button, shape), shape, 4)
    z = _encode(bundle['model'], history, lambda: None)
    def lookup(index):
        return tuple(table[button, index] for table in bundle['tables'])
    states, bare, views = _views(z, switches, bundle['decoder'], lookup)
    result = dict(state=states, bare=bare)
    for name, (w, b) in bundle['heads'].items():
        scores = views[name][:, None, :] @ w[button] + b[button]
        result[name] = _pack(scores[:, 0])
    return result
