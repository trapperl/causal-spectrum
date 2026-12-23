"""013. Diagnose and revise a fitted 012 dynamics model from pixels and commands."""
from itertools import product

import numpy as np

import diagnose_vision as optics
import glide_model as gm
import glide_plan as plan
import glide_vision as vision


# Two motor pairs may change independently, then complex inertia and four harmonics.
MASKS = np.array(list(product((False, True), repeat=4)))
ENABLE = MASKS[:, [0, 1, 2, 3, 3, 3, 3]]
SCALES = np.array([1.25, 1.25, .35, .23, .23, .23, .23])
BUDGET = 16
ACTIONS = np.arange(5)


def _complex(x):
    return x[..., 0] + 1j*x[..., 1]


def _pair(v):
    return np.stack((v.real, v.imag), axis=-1)


def _features(x, v, a):
    z = gm._inputs(x, v, a)
    return np.concatenate((z[..., 3:5], _complex(v)[..., None], z[..., 5:]), axis=-1)


def _weights(old, delta):
    w = old.copy()
    w[:, 3:5] += _pair(delta[:, :2])
    w[:, 1] += _pair(delta[:, 2])
    w[:, 2] += _pair(1j*delta[:, 2])
    w[:, 5:] += _pair(delta[:, 3:])
    return w


def hypotheses(old, design, residual, sigma):
    """Solve all 16 grouped complex regressions. A masked term has zero update."""
    gram = design.conj().swapaxes(1, 2) @ design
    rhs = (design.conj().swapaxes(1, 2) @ residual[..., None])[..., 0]
    z = ENABLE * SCALES
    matrices = (gram[:, None]*z[None, :, :, None]*z[None, :, None, :]
                + sigma[:, None, None, None]**2*np.eye(7))
    vec = z[None] * rhs[:, None]
    fitted = np.linalg.solve(matrices, vec[..., None])[..., 0]
    # Quadratic loss with a Gaussian prior, plus the log-volume penalty.
    explained = (vec.conj()*fitted).sum(2).real
    penalty = np.linalg.slogdet(matrices/sigma[:, None, None, None]**2)[1]
    score = penalty - explained / sigma[:, None]**2
    best = score.argmin(axis=1)
    axes = MASKS[best]
    different = ((MASKS[None, :, :2].any(2) != axes[:, None, :2].any(2))
                 | (MASKS[None, :, 2:] != axes[:, None, 2:]).any(2))
    runner = np.where(different, score, np.inf).argmin(axis=1)
    ids = np.arange(len(old))
    deltas = fitted*z[None]
    return dict(weights=_weights(old, deltas[ids, best]), axes=axes,
                runner=MASKS[runner], margin=score[ids, runner]-score[ids, best],
                scores=score, deltas=deltas, covariance=np.linalg.inv(matrices[:, -1]))


def _information(fit, pos, vel):
    """Choose the first of 25 candidate pairs using observed feature coverage.

    Rank the two-row designs by log det(I + Z C Z*). Approximate the
    second position using the winning model. Also reward disagreement about
    the first transition between plausible rival diagnoses.
    """
    n = len(pos)
    a = np.broadcast_to(ACTIONS, (n, 5))
    p, v = [np.broadcast_to(u[:, None], (n, 5, 2)) for u in (pos, vel)]
    x = _features(p, v, a)
    p1, v1 = gm.move(fit['weights'], p, v, a)
    y = _features(p1, v1, a)
    # Expand just the action columns for the second decision.
    y = np.broadcast_to(y[:, :, None, :], (n, 5, 5, 7)).copy()
    y[..., :2] = gm.BUTTONS
    c = fit['covariance']
    xc = (x*SCALES) @ c
    yc = (y*SCALES) @ c[:, None]
    xx = (xc*(x*SCALES).conj()).sum(-1).real
    yy = (yc*(y*SCALES).conj()).sum(-1).real
    xy = (xc[:, :, None]*(y*SCALES).conj()).sum(-1)
    volume = (1+xx[:, :, None])*(1+yy)-abs(xy)**2
    predictions = x @ fit['deltas'].swapaxes(1, 2)
    s = fit['scores']
    prob = np.exp(-.25*(s-s.min(axis=1, keepdims=True)))
    prob /= prob.sum(axis=1, keepdims=True)
    mean = (prob[:, None]*predictions).sum(axis=2, keepdims=True)
    variance = (prob[:, None]*abs(predictions-mean)**2).sum(axis=2)
    utility = np.log(np.maximum(1., volume.max(axis=2))) + np.log1p(variance/.04)
    return utility.argmax(axis=1)


def monitor(model, movie, actions):
    """Alarm time and visual calibration from a watch movie, without event labels.

    The first two frames precede the first action. The alarm does not determine
    whether the scheduled diagnostic window runs. All worlds get the same budget.
    """
    frames = optics.analyze(model['detector'], movie)
    x, seen = frames['xy'], frames['seen']
    vel = gm.wrap(x[:, 1:]-x[:, :-1])
    _, forecast = gm.move(model['weights'], x[:, 1:-1], vel[:, :-1], actions)
    bad = np.linalg.norm(vel[:, 1:]-forecast, axis=-1) > .19
    valid = seen[:, 2:] & seen[:, 1:-1] & seen[:, :-2]
    alarms = ((bad & valid) | frames['appearance'][:, 2:]
              | (frames['pose'][:, 2:] != 0).any(2))
    first = np.where(alarms.any(1), alarms.argmax(1)+1, 0)
    return dict(alarm=first, pose=frames['pose'][:, -1],
                appearance=frames['appearance'][:, -4:].sum(1) >= 3)


def resolve_translation(registered, pose, predicted):
    """Choose between a translated view and a translated background alone.

    Both produce the same background match. With only the scenery shifted,
    undoing the translation also shifted the measured light in error.
    """
    if np.any(pose[..., 0]):
        raise ValueError('This two-hypothesis test requires a pure translation')
    backdrop = (registered + pose[..., 1:]) % 32.
    use_backdrop = ((gm.wrap(backdrop-predicted)**2).sum(-1)
                    < (gm.wrap(registered-predicted)**2).sum(-1))
    return np.where(use_backdrop[..., None], backdrop, registered)


def _labels(pose, appearance, axes):
    return np.column_stack(((pose != 0).any(1), appearance, axes[:, :2].any(1), axes[:, 2:]))


class Investigator:
    """Batched online learner. An external controller may supply any legal probes."""
    def __init__(self, model, calibration, first_two):
        self.detector = model['detector']
        self.pose = calibration['pose'].copy()
        self.appearance = calibration['appearance'].copy()
        self.old = model['weights'].copy()
        n = len(self.old)
        self.sigma = np.where(self.appearance, .080, .035)
        self.design = np.zeros((n, BUDGET, 7), complex)
        self.residual = np.zeros((n, BUDGET), complex)
        self.t = 0
        self.state = gm.initialize(self.old, *self.decode(first_two))
        self.fit = hypotheses(self.old, self.design, self.residual, self.sigma)

    def decode(self, frames):
        return optics.decode(self.detector, frames, self.pose, self.appearance)

    def choose(self):
        if self.t >= BUDGET:
            raise ValueError('Diagnostic window exhausted')
        return _information(self.fit, self.state['pos'], self.state['vel'])

    def update(self, action, frames):
        a = np.asarray(action)
        if (self.t >= BUDGET or a.shape != (len(self.old),) or a.dtype.kind not in 'iu'
                or a.min() < 0 or a.max() > 4):
            raise ValueError('Unexpected probe')
        xy, ok = self.decode(frames)
        if xy.shape[1] != 1:
            raise ValueError('One frame per probe required')
        x, v = self.state['pos'], self.state['vel']
        speed = gm.wrap(xy[:, 0]-x)
        use = self.state['consecutive'] & ok[:, 0] & (abs(speed).max(1) < 5.93)
        # The response is an innovation against the *unmodified* discovery model.
        old_speed = np.einsum('ni,nij->nj', gm._inputs(x, v, a), self.old)
        self.design[use, self.t] = _features(x, v, a)[use]
        self.residual[use, self.t] = _complex(speed-old_speed)[use]
        self.t += 1
        self.fit = hypotheses(self.old, self.design, self.residual, self.sigma)
        self.state['weights'] = self.fit['weights']
        gm.observe(self.state, a, xy[:, 0], ok[:, 0], adapt=False)

    def guess(self, runner=False):
        return _labels(self.pose, self.appearance, self.fit['runner' if runner else 'axes'])

    def repaired(self, reset=False):
        w = self.fit['weights']
        if reset:
            # Unrestricted revision on exactly the same active samples and prior.
            w = _weights(self.old, self.fit['deltas'][:, -1])
        return dict(detector=self.detector, weights=w, pose=self.pose, appearance=self.appearance)


def export(model, i=0):
    """Persist a repaired controller without trajectory, seed or hidden state."""
    return dict(format='diagnose-v1', detector=vision.export(model['detector'], i),
                weights=model['weights'][i].tolist(), pose=model['pose'][i].tolist(),
                appearance=bool(model['appearance'][i]))


def load(obj):
    if (not isinstance(obj, dict) or set(obj) != {'format', 'detector', 'weights', 'pose', 'appearance'}
            or obj['format'] != 'diagnose-v1' or type(obj['appearance']) is not bool):
        raise ValueError('Wrong diagnosis model schema')
    pose = np.asarray(obj['pose'])
    w = np.asarray(obj['weights'], float)
    if (pose.shape != (3,) or pose.dtype.kind not in 'iu'
            or np.any(pose < 0) or np.any(pose >= (4, 32, 32))
            or w.shape != (9, 2) or not np.isfinite(w).all() or abs(w).max() > 16):
        raise ValueError('Invalid calibration or weight')
    return dict(detector=vision.load(obj['detector']), weights=w[None],
                pose=pose[None], appearance=np.array([obj['appearance']]))


def read_frames(model, frames):
    return optics.decode(model['detector'], frames, model['pose'], model['appearance'])


class Pilot:
    """One repaired controller. Goal picture comes from the original camera."""
    def __init__(self, model, first_two, goal):
        self.model = model
        self.state = gm.initialize(model['weights'], *read_frames(
            model, np.asarray(first_two).reshape(1, 2, 32, 32)))
        target, ok = vision.encode(model['detector'], np.asarray(goal).reshape(1, 1, 32, 32))
        if not ok[0, 0]:
            raise ValueError('Missing goal')
        self.goal = target[:, 0]

    def choose(self):
        s = self.state
        return int(plan.select(s['weights'], s['pos'], s['vel'], self.goal)[0])

    def update(self, action, frame):
        if type(action) is not int or not 0 <= action <= 4:
            raise ValueError('Expected one command from 0 to 4')
        xy, ok = read_frames(self.model, np.asarray(frame).reshape(1, 1, 32, 32))
        gm.observe(self.state, np.array([action]), xy[:, 0], ok[:, 0], adapt=False)
