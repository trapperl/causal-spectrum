"""014–018. Streaming investigation on one shared clock, without simulator imports."""
import numpy as np

import diagnose_model as dm
import diagnose_vision as optics
import glide_model as gm
import glide_plan as plan
import glide_vision as vision
from patrol_memory import Bank


ARMS = ('frozen', 'clock', 'full', 'passive', 'adaptive', 'memory')
PREFIX = np.array([1, 3, 1, 4])
LIMIT = 16


def _reasonable(w):
    """Bound poorly identified corrections without projecting onto a true regime."""
    w = w.copy()
    speed = np.linalg.norm(w[:, 1:3], ord=2, axis=(1, 2))
    w[:, 1:3] /= np.maximum(1., speed/.96)[:, None, None]
    w[:, 3:5] = w[:, 3:5].clip(-1.9, 1.9)
    w[:, 5:] = w[:, 5:].clip(-.42, .42)
    return w


class Fleet:
    """Independent actors. Rows never share observations, detectors or memory."""

    def __init__(self, detector, weights, warm, policies, moving_camera=False):
        self.kind = np.asarray(policies)
        n = len(weights)
        if (self.kind.shape != (n,) or not np.isin(self.kind, ARMS).all()
                or warm.shape != (n, 2, 32, 32)):
            raise ValueError('Expected a policy and two images per world')
        self.detector, self.moving = detector, moving_camera
        xy, seen, _ = self.decode(warm)
        self.state = gm.initialize(weights, xy, seen)
        self.bank = Bank(weights)
        self.goal = None
        self.tick = 0
        self.age = np.full(n, -1)
        self.previous = np.zeros(n, bool)
        self.sigma = np.full(n, .035)
        self.x = np.zeros((n, LIMIT, 9))
        self.y = np.zeros((n, LIMIT, 2))
        self.valid = np.zeros((n, LIMIT), bool)
        self.source = weights.copy()
        self.proposed = np.zeros(n, int)
        self.auto = np.isin(self.kind, ('adaptive', 'memory'))
        self.sensitive = self.auto | np.isin(self.kind, ('full', 'passive'))

    def decode(self, frames):
        if self.moving:
            d = optics.analyze(self.detector, frames)
            return d['xy'], d['seen'], d['appearance']
        xy, ok = vision.encode(self.detector, frames)
        return xy, ok, np.zeros_like(ok)

    def set_goal(self, pictures):
        xy, ok = vision.encode(self.detector, pictures)
        if xy.shape[1] != 1 or not ok.all():
            raise ValueError('Expected one visible original-view goal picture per actor')
        self.goal = xy[:, 0]

    def _begin(self, start):
        self.age[start] = 0
        self.x[start] = 0.
        self.y[start] = 0.
        self.valid[start] = False
        self.source[start] = self.state['weights'][start]
        self.proposed[start] = PREFIX[0]

    def choose(self, torch=None, verify=False):
        if self.goal is None:
            raise ValueError('Set a goal before choosing a command')
        if self.tick % 32 == 12:
            self._begin((self.kind == 'clock') & (self.age < 0))
        s = self.state
        # Evaluate exactly the same planner for every row, including probe overrides.
        normal = plan.select(s['weights'], s['pos'], s['vel'], self.goal, torch, verify)
        probing = (self.age >= 0) & (self.kind != 'passive')
        return np.where(probing, self.proposed, normal), probing

    def _revise(self, indices, recalled, committed):
        if len(indices) == 0:
            return
        x, y = self.x[indices], self.y[indices]
        prior, sigma = self.source[indices], self.sigma[indices]
        z = np.concatenate((x[:, :, 3:5], dm._complex(x[:, :, 1:3])[:, :, None],
                            x[:, :, 5:]), axis=2)
        residual = dm._complex(y - x @ prior)
        fit = dm.hypotheses(prior, z, residual, sigma)
        candidate = _reasonable(fit['weights'])
        age = self.age[indices]
        valid = self.valid[indices].sum(axis=1)
        both = (abs(x[:, :, 3:5]) > .5).any(axis=1).all(axis=1)
        # Clock takes exactly eight commands. Full and passive gather sixteen.
        # The adaptive policy can stop at four-step checkpoints. It waits longer
        # if spatial forcing is implicated or the winning explanation is weak.
        credible = (fit['margin'] > 2.) & both & (valid >= 4)
        stop = ((age == LIMIT) | ((self.kind[indices] == 'clock') & (age == 8))
                | (self.auto[indices] & credible & ((age % 4) == 0)
                   & (~fit['axes'][:, 3] | (valid >= 11))))
        checkpoint = (age % 4 == 0) & (valid >= 3)
        # Interim updates also let the passive control use observations for pursuit.
        self.state['weights'][indices[checkpoint]] = candidate[checkpoint]
        memory = (self.kind[indices] == 'memory') & checkpoint
        if memory.any():
            matches = self.bank.match(self.source, self.x, self.y, self.valid, self.sigma)
            picked = memory & (matches[indices] >= 0)
            chosen = indices[picked]
            recalled[chosen] = matches[chosen]
            self.state['weights'][chosen] = self.bank.weights[chosen, matches[chosen]]
            stop |= picked
        committed[indices[stop & checkpoint]] = True
        self.age[indices[stop]] = -1
        need = ~stop & (self.kind[indices] != 'passive')
        if need.any():
            rows = indices[need]
            reduced = {k: v[need] for k, v in fit.items()}
            reduced['weights'] = candidate[need]
            s = self.state
            self.proposed[rows] = dm._information(reduced, s['pos'][rows], s['vel'][rows])

    def observe(self, a, xy, seen, appearance):
        """Accept one command and corresponding camera estimates, no reward or labels."""
        s = self.state
        x, v = s['pos'], s['vel']
        a = np.asarray(a)
        if a.shape != self.age.shape or a.dtype.kind not in 'iu' or a.min() < 0 or a.max() > 4:
            raise ValueError('One valid integer command per actor required')
        forecast, _ = gm.move(s['weights'], x, v, a)
        self.sigma[seen] = np.where(appearance[seen], .080, .035)
        usable = seen & s['consecutive']
        error = np.linalg.norm(gm.wrap(xy-forecast), axis=1)
        moderate = usable & (error > 4.5*self.sigma)
        surprise = usable & ((error > 8*self.sigma) | (moderate & self.previous))
        alarm = surprise & self.sensitive & (self.age < 0)
        self.previous = moderate & (self.age < 0) & ~alarm
        active = self.age >= 0
        velocity = gm.wrap(xy-x)
        rows = np.flatnonzero(active & usable & (abs(velocity).max(axis=1) < 5.93))
        columns = self.age[rows]
        self.x[rows, columns] = gm._inputs(x[rows], v[rows], a[rows])
        self.y[rows, columns] = velocity[rows]
        self.valid[rows, columns] = True
        gm.observe(s, a, xy, seen, adapt=False)
        self.age[active] += 1
        early = active & (self.age < len(PREFIX))
        self.proposed[early] = PREFIX[self.age[early]]
        recalled = np.full(len(a), -1, int)
        committed = np.zeros(len(a), bool)
        fit = (self.age >= len(PREFIX)) & ((self.kind != 'passive') | (self.age % 4 == 0))
        self._revise(np.flatnonzero(fit), recalled, committed)
        saved = self.bank.save(s['weights'], committed & (recalled < 0) & (self.kind == 'memory'))
        self._begin(alarm)
        self.tick += 1
        return dict(predicted=forecast, alarm=alarm, recalled=recalled,
                    saved=saved, committed=committed)

    def export(self, i=0):
        """Long-term state for a fresh flight. Unfinished investigations are omitted."""
        return dict(format='patrol-v1', detector=vision.export(self.detector, i),
                    weights=self.state['weights'][i].tolist(), bank=self.bank.export(i),
                    moving=bool(self.moving))


class Pilot:
    """Single-world standalone or host-controlled pilot. Observations are pixels only."""
    def __init__(self, obj, first_two, goal):
        if (not isinstance(obj, dict) or obj.get('format') != 'patrol-v1'
                or set(obj) != {'format', 'detector', 'weights', 'bank', 'moving'}
                or type(obj['moving']) is not bool):
            raise ValueError('Expected patrol-v1')
        w = np.asarray(obj['weights'], float)
        if w.shape != (9, 2) or not np.isfinite(w).all() or abs(w).max() > 16:
            raise ValueError('Invalid motion coefficients')
        f = Fleet(vision.load(obj['detector']), w[None], np.asarray(first_two)[None],
                  ['memory'], obj['moving'])
        f.bank = Bank.load(obj['bank'])
        self.actor = f
        self.set_goal(goal)

    def set_goal(self, picture):
        self.actor.set_goal(np.asarray(picture)[None, None])

    def choose(self):
        a, probe = self.actor.choose()
        return int(a[0]), bool(probe[0])

    def update(self, command, frame):
        xy, seen, app = self.actor.decode(np.asarray(frame)[None, None])
        log = self.actor.observe(np.asarray([command]), xy[:, 0], seen[:, 0], app[:, 0])
        return dict(alarm=bool(log['alarm'][0]), recalled=int(log['recalled'][0]),
                    position=self.actor.state['pos'][0].copy())

    def export(self):
        return self.actor.export()
