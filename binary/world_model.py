"""010. A sparse Walsh model of four lamps, switches and buttons.

Each column of x gives the current lamps in bits 0..3 and switches in
bits 4..7. The second axis identifies the button. Training labels y are
observed next lamps. Only the correlations of *changes* are learned.
The single-world interface needs NumPy and the saved JSON, no simulator.
"""
import json
from pathlib import Path

import numpy as np


_BITS = 1 << np.arange(4, dtype=np.int64)
_ORDER = np.array([m.bit_count() for m in range(256)], np.int8)
_IDS = np.arange(256)
# Walsh character chi_m(x) = (-1)^popcount(m & x). Mask zero is the bias.
_WALSH = 1 - 2*(_ORDER[_IDS[:, None] & _IDS] % 2)
_SIGNS = (2*((_IDS[:16, None] & _BITS) > 0) - 1).astype(np.int8)
_BATCH = 512  # button histories, at most 128 MiB of float32 characters
_FORMAT = 'walsh-lamps-v1'
_MAX_JSON = 128 * 1024


def _number(value, lo, hi):
    if (not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_))
            or not lo <= int(value) <= hi):
        raise ValueError(f'Expected an integer from {lo} to {hi}')
    return int(value)


def _array(value, lo, hi):
    a = np.asarray(value)
    if a.dtype.kind not in 'iu' or not a.size or int(a.min()) < lo or int(a.max()) > hi:
        raise ValueError(f'Expected a nonempty integer array from {lo} to {hi}')
    return np.ascontiguousarray(a, dtype=np.int64)


def _contexts(x, torch):
    a = _array(x, 0, 255)
    if a.ndim != 3 or a.shape[1] != 4:
        raise ValueError('Expected contexts shaped (worlds, 4, observations)')
    if torch is not None and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    return a


def _settings(degree, k):
    degree = _number(degree, 1, 8)
    if degree not in (1, 2, 3, 8):
        raise ValueError('Choose degree 1, 2, 3 or 8')
    return degree, _number(k, 1, int((_ORDER <= degree).sum()))


def fit(x, y, degree=2, k=4, torch=None):
    """Fit each world, button and output bit separately, with no shared labels.

    The target is +1 for a toggle and -1 otherwise. Keep the k largest
    absolute sums, preferring smaller masks on ties. Each sample counts
    once, including repeated contexts. Training uses 1..256 samples per button.
    """
    degree, k = _settings(degree, k)
    x, y = _contexts(x, torch), _array(y, 0, 15)
    n, _, t = x.shape
    if y.shape != x.shape or t > 256:
        raise ValueError('Expected matching x and y with at most 256 samples per button')
    x, y = x.reshape(-1, t), y.reshape(-1, t)
    candidates = _IDS[_ORDER <= degree]
    basis = np.ascontiguousarray(_WALSH[:, candidates])
    masks = np.empty((4*n, 4, k), dtype=np.int64)
    weights = np.empty_like(masks)
    if torch is not None:
        basis = torch.tensor(basis, dtype=torch.float32, device='cuda')
        candidates = torch.tensor(candidates, dtype=torch.int32, device='cuda')
    for i in range(0, len(x), _BATCH):
        sl = slice(i, i+_BATCH)
        signs = _SIGNS[(x[sl] & 15) ^ y[sl]]
        if torch is None:
            corr = np.einsum('bto,btm->bom', signs, basis[x[sl]], dtype=np.int16)
            # Promote before multiplying by 256 to rank the ties.
            corr = corr.astype(np.int32)
            rank = np.abs(corr)*256 - candidates
            ids = np.argsort(-rank, axis=-1)[..., :k]
            masks[sl] = candidates[ids]
            weights[sl] = np.take_along_axis(corr, ids, axis=-1)
        else:
            # All intermediate signed sums have magnitude at most 256.
            features = basis[torch.tensor(x[sl], device='cuda')]
            labels = torch.tensor(signs, dtype=torch.float32, device='cuda')
            corr = torch.bmm(labels.transpose(1, 2), features).to(torch.int32)
            del features
            # Unique integer keys remove any reliance on topk tie ordering.
            ids = (corr.abs()*256 - candidates).topk(k, dim=-1).indices
            masks[sl] = candidates[ids].cpu().numpy()
            weights[sl] = corr.gather(2, ids).cpu().numpy()
    return dict(degree=degree, k=k, samples=t, masks=masks.reshape(n, 4, 4, k),
                weights=weights.reshape(n, 4, 4, k))


def _checked(model, n):
    if not isinstance(model, dict) or set(model) != {'degree', 'k', 'samples', 'masks', 'weights'}:
        raise ValueError('Unexpected model fields')
    degree, k = _settings(model['degree'], model['k'])
    t = _number(model['samples'], 1, 256)
    masks = _array(model['masks'], 0, 255)
    weights = _array(model['weights'], -t, t)
    if (masks.shape != (n, 4, 4, k) or weights.shape != masks.shape
            or (_ORDER[masks] > degree).any() or (np.diff(np.sort(masks), axis=-1) == 0).any()
            or ((weights+t) % 2).any()):
        raise ValueError('Invalid model shape, masks or correlation counts')
    return dict(degree=degree, k=k, samples=t, masks=masks, weights=weights)


def _predict(model, x, torch, with_margin):
    x = _contexts(x, torch)
    n, _, t = x.shape
    model = _checked(model, n)
    k = model['k']
    x = x.reshape(-1, t)
    masks = model['masks'].reshape(-1, 4, k)
    weights = model['weights'].reshape(-1, 4, k)
    result = np.empty_like(x)
    if with_margin:
        margins = np.empty((len(x), 4, t), np.int64)
    if torch is not None:
        basis = torch.tensor(_WALSH, device='cuda', dtype=torch.float32)
        bits = torch.tensor(_BITS[:, None], device='cuda')
    batch = min(_BATCH, 8192//k)
    for i in range(0, len(x), batch):
        sl = slice(i, i+batch)
        m, w = masks[sl], weights[sl]
        if torch is not None:
            m = torch.tensor(m, device='cuda')
            w = torch.tensor(w, device='cuda', dtype=torch.float32).reshape(-1, 1, k)
        for j in range(0, t, 256):
            cols = slice(j, j+256)
            q = x[sl, cols]
            if torch is None:
                chars = _WALSH[m[..., None], q[:, None, None, :]]
                votes = np.einsum('bok,bokt->bot', w, chars, dtype=np.int64)
                result[sl, cols] = (q & 15) ^ ((votes > 0)*_BITS[:, None]).sum(axis=1)
                if with_margin:
                    margins[sl, :, cols] = np.abs(votes)
            else:
                # Each product is an integer of magnitude <=256, sums <=65536.
                q = torch.tensor(q, device='cuda')
                chars = basis[m[..., None], q[:, None, None, :]]
                votes = torch.bmm(w, chars.reshape(-1, k, q.shape[1])).reshape(len(q), 4, -1)
                next_state = (q & 15) ^ ((votes > 0)*bits).sum(dim=1)
                result[sl, cols] = next_state.cpu().numpy()
                if with_margin:
                    margins[sl, :, cols] = votes.abs().cpu().numpy()
    result = result.reshape(n, 4, t)
    if with_margin:
        return result, margins.reshape(n, 4, 4, t)
    return result


def predict(model, x, torch=None):
    """Return next lamp masks in x's shape. A tied vote leaves a lamp alone."""
    return _predict(model, x, torch, False)


def predict_with_margin(model, x, torch=None):
    """Also return absolute votes (N,4,4,T), low bit first. These are uncalibrated."""
    return _predict(model, x, torch, True)


def dumps(model):
    """Encode a single world without any training examples or simulator state."""
    obj = _checked(model, 1)
    for key in ('masks', 'weights'):
        obj[key] = obj[key].tolist()
    return json.dumps(dict(format=_FORMAT, **obj), sort_keys=True, separators=(',', ':'))


def loads(text):
    if not isinstance(text, str) or len(text) > _MAX_JSON:
        raise ValueError('Expected one small JSON model')
    obj = json.loads(text)
    if not isinstance(obj, dict) or obj.pop('format', None) != _FORMAT:
        raise ValueError('Unknown world model format')
    return _checked(obj, 1)


def save(model, path):
    Path(path).write_text(dumps(model)+'\n', encoding='utf-8')


def load(path):
    with Path(path).open(encoding='utf-8') as stream:
        return loads(stream.read(_MAX_JSON + 1))


def _single(model, state, switches, button):
    x = _number(state, 0, 15) + 16*_number(switches, 0, 15)
    b = _number(button, 0, 3)
    pred, margin = predict_with_margin(model, np.full((1, 4, 1), x))
    return int(pred[0, b, 0]), margin[0, b, :, 0]


def infer(model, state, switches, button):
    """Predict a single intervention on the learned world."""
    return _single(model, state, switches, button)[0]


def vector(model, state, switches, button):
    """Eight float32 features for an external adapter, low bit first per group.

    The first four are predicted lamp bits. The last four are signed toggle
    votes divided by k*samples, a bound on their absolute size.
    """
    pred, margin = _single(model, state, switches, button)
    scores = _SIGNS[int(state) ^ pred]*margin/(int(model['k'])*int(model['samples']))
    return np.concatenate(((pred & _BITS) > 0, scores)).astype(np.float32)


def attach(model, x, embeddings, torch=None):
    """Append vector() to each host embedding, with no simulator or future labels.

    x is (worlds, 4, observations). The host adds its own feature dimension.
    Output is float32, ready for a downstream head. No gradients cross the API.
    """
    x = _contexts(x, torch)
    h = np.asarray(embeddings, dtype=np.float32)
    if h.ndim != 4 or h.shape[:-1] != x.shape or not np.isfinite(h).all():
        raise ValueError('Expected finite embeddings shaped like x plus a feature dimension')
    pred, margins = predict_with_margin(model, x, torch)
    bits = (pred[..., None] & _BITS) > 0
    signs = _SIGNS[(x & 15) ^ pred]
    scores = signs*margins.swapaxes(2, 3)/(int(model['k'])*int(model['samples']))
    return np.concatenate((h, bits, scores), axis=-1, dtype=np.float32)


def plan(model, state, goal, controls=None):
    """Shortest predicted path in at most two steps, breaking ties by menu order.

    Each allowed {switches, button} may be reused. If omitted, try all 64.
    A predicted route does not certify success on a real machine.
    """
    state, goal = _number(state, 0, 15), _number(goal, 0, 15)
    if controls is None:
        controls = [dict(switches=s, button=b) for s in range(16) for b in range(4)]
    if not isinstance(controls, (list, tuple)) or len(controls) > 64:
        raise ValueError('Expected up to 64 allowed controls')
    menu = []
    for action in controls:
        if not isinstance(action, dict) or set(action) != {'switches', 'button'}:
            raise ValueError('Each control requires switches and button')
        menu.append((_number(action['switches'], 0, 15), _number(action['button'], 0, 3)))
    table = predict(model, np.broadcast_to(_IDS, (1, 4, 256)))[0]
    paths = [(state, [])]
    for depth in range(3):
        following = []
        for current, steps in paths:
            if current == goal:
                return dict(found=True, steps=steps)
            if depth < 2:
                for s, b in menu:
                    nxt = int(table[b, current + 16*s])
                    step = dict(state=current, switches=s, button=b, next_state=nxt)
                    following.append((nxt, steps+[step]))
        paths = following
    return dict(found=False, steps=[])


def _schema(fields, required):
    return dict(type='object', properties=fields, required=required, additionalProperties=False)


_FOUR = dict(type='integer', minimum=0, maximum=15)
_CONTROL = _schema(dict(switches=_FOUR, button=dict(type='integer', minimum=0, maximum=3)),
                   ['switches', 'button'])
TOOLS = [
    dict(name='predict', description='Predict the next four lamp bits after one button press.',
         parameters=_schema(dict(state=_FOUR, **_CONTROL['properties']), ['state', 'switches', 'button'])),
    dict(name='plan', description='Find a predicted route to the goal in up to two presses.',
         parameters=_schema(dict(state=_FOUR, goal=_FOUR,
                                 controls=dict(type='array', items=_CONTROL, maxItems=64)),
                            ['state', 'goal'])),
]


def tool(model, request):
    """Dispatch only these two read-only JSON operations, with no external calls."""
    if not isinstance(request, dict) or set(request) != {'name', 'arguments'}:
        raise ValueError('Expected a tool name and arguments')
    args = request['arguments']
    if isinstance(args, dict):
        if request['name'] == 'predict' and set(args) == {'state', 'switches', 'button'}:
            pred, margin = _single(model, **args)
            return dict(next_state=pred, margins=margin.tolist())
        if request['name'] == 'plan' and set(args) in ({'state', 'goal'}, {'state', 'goal', 'controls'}):
            return plan(model, **args)
    raise ValueError('Unsupported tool or arguments')
