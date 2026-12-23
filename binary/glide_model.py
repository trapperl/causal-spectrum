"""012. Learn motion from movies and actions. No simulator dependencies."""
import json
from pathlib import Path

import numpy as np

import glide_plan as planner
import glide_vision as vision

SIZE = 32.
BUTTONS = np.array([[0., 0.], [1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
FORMAT = 'glide-movie-v1'


def wrap(difference):
    return (difference + 16.) % SIZE - 16.


def _inputs(x, v, a):
    x = np.asarray(x)
    p, q = (x*(2*np.pi/SIZE)).reshape(-1, 2).T
    harmonics = np.stack((np.sin(p), np.cos(p), np.sin(q), np.cos(q)), axis=-1)
    return np.concatenate((np.ones((*x.shape[:-1], 1)), v, BUTTONS[a],
                           harmonics.reshape(*x.shape[:-1], 4)), axis=-1)


def move(w, x, v, a):
    features = _inputs(x, v, a)
    speed = np.clip(np.einsum('n...i,nij->n...j', features, w), -6., 6.)
    return (x+speed) % SIZE, speed


def _ridge(inputs, outputs, valid, columns):
    keep = np.asarray(columns)
    x = inputs[..., keep]*valid[..., None]
    xt = x.swapaxes(-2, -1)
    gram = xt @ x + 0.05*np.eye(len(keep))
    weights = np.zeros((len(inputs), 9, 2))
    weights[:, keep] = np.linalg.solve(gram, xt @ outputs)
    return weights


def fit_motion(x, seen, commands):
    """Identify dynamics with a chronological validation tail. x comes from pixels."""
    x, seen, a = np.asarray(x, float), np.asarray(seen), np.asarray(commands)
    if (a.ndim != 2 or not a.size or a.shape[1] < 64 or x.shape != (len(a), a.shape[1]+1, 2)
            or seen.shape != x.shape[:2] or seen.dtype != np.bool_ or not np.isfinite(x).all()
            or a.dtype.kind not in 'iu' or a.min() < 0 or a.max() > 4):
        raise ValueError('Expected aligned finite movie coordinates, visibility and actions 0..4')
    velocity = wrap(x[:, 1:]-x[:, :-1])
    valid = (seen[:, :-2] & seen[:, 1:-1] & seen[:, 2:] &
             (np.max(np.abs(velocity[:, :-1]), axis=2) <= 6.5) &
             (np.max(np.abs(velocity[:, 1:]), axis=2) <= 6.5))
    z = _inputs(x[:, 1:-1], velocity[:, :-1], a[:, 1:])
    y = velocity[:, 1:]
    cut = 3*len(z[0])//4
    if (valid[:, :cut].sum(1) < 24).any() or (valid[:, cut:].sum(1) < 8).any():
        raise ValueError('Too few observed transitions for fitting and validation')
    errors, models = [], []
    for cols in (range(5), range(9)):
        candidate = _ridge(z[:, :cut], y[:, :cut], valid[:, :cut], cols)
        residual = (z[:, cut:] @ candidate-y[:, cut:])*valid[:, cut:, None]
        errors.append((residual**2).sum(axis=(1, 2)))
        models.append(_ridge(z, y, valid, cols))
    # Only admit a spatial current if it cuts the validation error by at least 10%.
    spatial = errors[1] < .90*errors[0]
    chosen = np.where(spatial[:, None, None], models[1], models[0])
    return dict(weights=chosen, spatial=spatial, linear=models[0], harmonic=models[1],
                memoryless=_ridge(z, y, valid, [0, 3, 4, 5, 6, 7, 8]))


def fit(frames, commands):
    """Fit a batch of models. Only discovery pixels and issued commands enter."""
    detector = vision.fit(frames)
    x, seen = vision.encode(detector, frames)
    result = fit_motion(x, seen, commands)
    return dict(detector=detector, weights=result['weights'], spatial=result['spatial'])


def export(model, index=0):
    return dict(format=FORMAT, detector=vision.export(model['detector'], index),
                weights=model['weights'][index].tolist(), spatial=bool(model['spatial'][index]))


def load(obj):
    """Read one fitted model without any world parameters, seeds or example frames."""
    if (not isinstance(obj, dict) or set(obj) != {'format', 'detector', 'weights', 'spatial'}
            or obj['format'] != FORMAT or type(obj['spatial']) is not bool):
        raise ValueError('Wrong visual model schema')
    w = np.asarray(obj['weights'], dtype=float)
    if (w.shape != (9, 2) or not np.isfinite(w).all() or np.max(np.abs(w)) > 16
            or (not obj['spatial'] and w[5:].any())):
        raise ValueError('Invalid visual dynamics')
    return dict(detector=vision.load(obj['detector']), weights=w[None],
                spatial=np.array([obj['spatial']]))


def read(path):
    path = Path(path)
    if path.stat().st_size > 128*1024:
        raise ValueError('Model is too large')
    return load(json.loads(path.read_text(encoding='utf-8')))


def initialize(weights, xy, seen):
    """Warm up from two readings. Never substitute ground truth if detection fails."""
    both = seen[:, 0] & seen[:, 1]
    last = np.where(seen[:, 1, None], xy[:, 1], xy[:, 0])
    vel = np.where(both[:, None], wrap(xy[:, 1]-xy[:, 0]), 0.)
    return dict(weights=weights.copy(), pos=last.copy(), vel=np.clip(vel, -6., 6.),
                consecutive=both, previous=seen[:, 1].copy(),
                hint=np.zeros((len(weights), 2)), changes=np.zeros(len(weights), int))


def _repair(state, action, measured, valid):
    """Two agreeing surprises identify a shared change to the thrust direction.

    Estimate a planar rotation by normalized dot/cross products. Removing the
    learned passive motion exposes the portion of the visual velocity due to
    the action. No true angle or change time is supplied.
    """
    w, v, p = state['weights'], state['vel'], state['pos']
    passive = np.einsum('ni,nij->nj', _inputs(p, v, np.zeros(len(v), int)), w)
    expected = np.einsum('ni,nij->nj', BUTTONS[action], w[:, 3:5])
    observed = wrap(measured-p) - passive
    unit = np.stack(((expected*observed).sum(1),
                     expected[:, 0]*observed[:, 1]-expected[:, 1]*observed[:, 0]), axis=1)
    size = np.linalg.norm(unit, axis=1)
    unit /= np.maximum(size, 1e-12)[:, None]
    evidence = (valid & (action != 0) & (size > .25) &
                (np.abs(wrap(measured-p)).max(axis=1) < 5.94))
    surprising = evidence & (unit[:, 0] < .65)
    change = surprising & ((unit*state['hint']).sum(axis=1) > .90)
    if change.any():
        pair = unit[change] + state['hint'][change]
        c, s = (pair / np.linalg.norm(pair, axis=1, keepdims=True)).T
        rotation = np.stack((c, s, -s, c), axis=1).reshape(-1, 2, 2)
        w[change, 3:5] = w[change, 3:5] @ rotation
        state['changes'][change] += 1
    state['hint'][evidence] = 0
    state['hint'][surprising & ~change] = unit[surprising & ~change]


def observe(state, action, measured, seen, adapt=True, coast=True):
    """Consume an action and a new reading. Propagate when the camera drops out."""
    x, v = state['pos'], state['vel']
    predicted, speed = move(state['weights'], x, v, action)
    if adapt:
        _repair(state, action, measured, seen & state['consecutive'])
    if not coast:
        predicted, speed = x, np.zeros_like(v)
    delta = np.where(state['previous'][:, None], wrap(measured-x),
                     speed + .5*wrap(measured-predicted))
    state['vel'] = np.where(seen[:, None], np.clip(delta, -6., 6.), speed)
    state['pos'] = np.where(seen[:, None], measured, predicted)
    state['consecutive'] = state['previous'] & seen
    state['previous'] = seen.copy()


class Pilot:
    """One standalone image controller. Each call takes only pixels and actions."""
    def __init__(self, model, first_two, goal):
        self.detector = model['detector']
        self.state = initialize(model['weights'], *vision.encode(
            self.detector, np.asarray(first_two).reshape(1, 2, 32, 32)))
        target, seen = vision.encode(self.detector, np.asarray(goal).reshape(1, 1, 32, 32))
        if not seen[0, 0]:
            raise ValueError('No visible target in the goal image')
        self.goal = target[:, 0]

    def choose(self):
        s = self.state
        return int(planner.select(s['weights'], s['pos'], s['vel'], self.goal)[0])

    def update(self, action, frame):
        if type(action) is not int or not 0 <= action <= 4:
            raise ValueError('Expected an integer command 0..4')
        xy, seen = vision.encode(self.detector, np.asarray(frame).reshape(1, 1, 32, 32))
        observe(self.state, np.array([action]), xy[:, 0], seen[:, 0])
