"""Sparse symbolic dynamics from unlabelled frames and issued commands only."""
import numpy as np

import glide_model as gm
import glide_vision as vision


def grammar(depth=5):
    """Generate phase sums, then sine/cosine, then optional products.

    Equivalent opposite frequencies share a single coefficient. Pure first
    harmonics already occur in the inherited linear model.
    """
    unit = {(1, 0), (-1, 0), (0, 1), (0, -1)}
    phases = {(0, 0)}
    for _ in range(depth):
        phases |= {(i+x, j+y) for i, j in phases for x, y in unit}
    return np.array([(i, j, c, v, a) for i, j in sorted(phases)
                     if i > 0 or (i == 0 and j > 0)
                     for c in (0, 1) for v in range(3) for a in range(3)
                     if abs(i)+abs(j) > 1 or v or a], dtype=int)


TERMS = grammar()
MAX = 3
EMPTY = np.zeros(5, int)


def describe(code):
    """Human-readable factor in coordinates X=2*pi*x/32 and Y=2*pi*y/32."""
    m, k, c, v, a = map(int, code)
    if not (m or k):
        return '0'
    phase = ''
    for num, axis in [(m, 'X'), (k, 'Y')]:
        if num:
            phase += ('-' if num < 0 else '+' if phase else '')
            phase += (str(abs(num)) if abs(num) != 1 else '') + axis
    parts = [('cos' if c else 'sin')+'('+phase+')']
    if v:
        parts.append(('vx', 'vy')[v-1])
    if a:
        parts.append(('ax', 'ay')[a-1])
    return ' * '.join(parts)


def _basis(z, codes):
    """z includes bias, velocity, signed commands and base harmonics."""
    x = np.arctan2(z[..., 5], z[..., 6])
    y = np.arctan2(z[..., 7], z[..., 8])
    m, k, c, v, a = codes.T
    angle = x[..., None]*m + y[..., None]*k
    return np.sin(angle+c*(np.pi/2))*z[..., v]*z[..., np.where(a, a+2, 0)]


def _regression(features, target, ridge=.013):
    xt = features.T
    return np.linalg.solve(xt @ features + ridge*np.eye(features.shape[1]), xt @ target)


def _search(z, y, dictionary):
    """Forward orthogonal selection, chronological validation, final refit."""
    cut = 3*len(z)//4
    train = z[:cut]
    chosen, accepted = [], []
    def loss(x, w):
        return np.mean((x[cut:] @ w-y[cut:])**2)
    best = loss(z, _regression(train, y[:cut]))
    for _ in range(MAX):
        # After removing the current span, rank terms by reduction in training
        # squared error across both outputs. Never select by test trajectory.
        q, _ = np.linalg.qr(train, mode='reduced')
        resid = y[:cut] - q @ (q.T @ y[:cut])
        d = dictionary[:cut]
        norm = np.maximum(1e-10, (d*d).sum(0)-((q.T @ d)**2).sum(0))
        score = ((d.T @ resid)**2).sum(1)/norm
        score[norm < .05] = -1
        score[chosen] = -1
        j = int(score.argmax())
        if score[j] <= 0:
            break
        chosen.append(j)
        design = np.column_stack((z, dictionary[:, chosen]))
        train = design[:cut]
        error = loss(design, _regression(train, y[:cut]))
        if error < best*.83 and best-error > .00015:
            accepted, best = chosen.copy(), error
    return TERMS[accepted]


def _selected(z, codes):
    return np.column_stack((z, _basis(z, codes)))


def fit(frames, commands, *, support=None, dense=False):
    """Fit one independent symbolic model per movie. Optionally reuse just structure."""
    detector = vision.fit(frames)
    xy, seen = vision.encode(detector, frames)
    actions = np.asarray(commands)
    n, length = xy.shape[:2]
    if (length < 21 or actions.shape != (n, length-1) or actions.dtype.kind not in 'iu'
            or actions.min() < 0 or actions.max() > 4):
        raise ValueError('Expected at least twenty aligned commands per movie')
    if support is not None:
        _check_codes(support, n)
    velocities = gm.wrap(xy[:, 1:]-xy[:, :-1])
    keep = (seen[:, :-2] & seen[:, 1:-1] & seen[:, 2:]
            & (abs(velocities[:, 1:]).max(axis=2) < 5.93))
    z = gm._inputs(xy[:, 1:-1], velocities[:, :-1], actions[:, 1:])
    old = np.zeros((n, 9, 2))
    coeff = np.zeros((n, 9+MAX, 2))
    code = np.zeros((n, MAX, 5), int)
    dense_weights = []
    for i in range(n):
        x, y = z[i, keep[i]], velocities[i, 1:][keep[i]]
        if len(x) < 18:
            raise ValueError('Insufficient visible transitions')
        old[i] = _regression(x, y)
        if support is None or dense:
            dictionary = _basis(x, TERMS)
        if support is None:
            use = _search(x, y, dictionary)
        else:
            use = support[i, (support[i, :, :2] != 0).any(1)]
        code[i, :len(use)] = use
        coeff[i, :9+len(use)] = _regression(_selected(x, use), y)
        if dense:
            # Same primitives and data. Fit all without discrete selection.
            # Scale optional columns to keep the original terms lightly penalized.
            design = np.column_stack((x, dictionary*.2))
            gram = design @ design.T + .013*np.eye(len(design))
            weights = design.T @ np.linalg.solve(gram, y)
            weights[9:] *= .2
            dense_weights.append(weights)
    obj = dict(detector=detector, weights=coeff, old=old, code=code)
    if dense:
        obj['dense'] = np.stack(dense_weights)
    return obj


def move(model, p, v, a, method='symbolic', mismatch=False):
    """Forecast from the model alone. All leading dimensions after world are optional."""
    n = len(p)
    if p.shape != v.shape or a.shape != p.shape[:-1] or n != len(model['weights']):
        raise ValueError('Unaligned input shapes')
    order = np.roll(np.arange(n), 1) if mismatch else np.arange(n)
    if method == 'old':
        return gm.move(model['old'][order], p, v, a)
    z = gm._inputs(p, v, a)
    if method == 'dense':
        features = np.concatenate((z, _basis(z, TERMS)), -1)
        speed = np.einsum('n...i,nij->n...j', features, model['dense'][order])
    elif method == 'symbolic':
        w = model['weights'][order]
        speed = np.einsum('n...i,nij->n...j', z, w[:, :9])
        x, y = (p.reshape(n, -1, 2)*np.pi/16).transpose(2, 0, 1)
        rows = np.arange(n)[:, None]
        features = z.reshape(n, -1, 9)
        for j in range(MAX):
            m, k, c, b, u = model['code'][order, j].T
            phase = m[:, None]*x + k[:, None]*y + c[:, None]*(np.pi/2)
            effect = (np.sin(phase)*features[rows, np.arange(x.shape[1]), b[:, None]]
                      *features[rows, np.arange(x.shape[1]), np.where(u, u+2, 0)[:, None]])
            speed += (effect[..., None]*w[:, None, 9+j]).reshape(p.shape)
    else:
        raise ValueError('Unknown prediction method')
    speed = speed.clip(-6., 6.)
    return (p+speed) % 32., speed


def _check_codes(code, n):
    if (not isinstance(code, np.ndarray) or code.shape != (n, MAX, 5)
            or code.dtype.kind not in 'iu' or (np.abs(code.astype(float)) > 5).any()):
        raise ValueError('Invalid expression array')
    legal = {tuple(t) for t in TERMS} | {tuple(EMPTY)}
    if any(tuple(t) not in legal for t in code.reshape(-1, 5)):
        raise ValueError('Expression outside the grammar')


def export(model, i=0):
    return dict(format='sparse-motion-v1', detector=vision.export(model['detector'], i),
                weights=model['weights'][i].tolist(), old=model['old'][i].tolist(),
                code=model['code'][i].tolist())


def load(obj):
    if (not isinstance(obj, dict) or obj.get('format') != 'sparse-motion-v1'
            or set(obj) != {'format','detector','weights','old','code'}):
        raise ValueError('Expected sparse-motion-v1')
    code = np.asarray(obj['code'])[None]
    _check_codes(code, 1)
    weights, old = np.asarray(obj['weights'], float), np.asarray(obj['old'], float)
    if (weights.shape != (9+MAX, 2) or old.shape != (9, 2)
            or not all(np.isfinite(a).all() and abs(a).max() <= 16 for a in (weights, old))):
        raise ValueError('Invalid weights')
    return dict(detector=vision.load(obj['detector']), weights=weights[None], old=old[None], code=code)
