"""Competing local dynamics, feedback and motor probes for an upright two-link rig."""
import numpy as np

import av_camera
import av_model as av
import bridge_rig
import gravity_model
import identify_probe
from free_plan import T, DT, error

NORMAL, FIELD, MOTOR, DRAG, HEAVY, LIGHT = range(6)
CAUSE = np.array([0, 1, 2, 3, 4, 4])
LOW = np.array([-2.65, -.55, -.65, 0., 0.])
HIGH = np.array([.65, .65, 1.8, 1.15, 1.15])
SIGMA = .00040


def maps(rig, load):
    """Linearize the trained map at rest. Separate contributions to the new rates."""
    delta = np.eye(5)*1.e-6
    def step(z):
        return bridge_rig.predict(rig, z[:, :4], z[:, 4])
    base = (step(delta)-step(-delta)).T/2.e-6
    rates = np.zeros((6, 2, 5))
    rates[FIELD, :, :2] = base[2:, :2]
    rates[MOTOR, :, 4] = base[2:, 4]
    rates[DRAG, :, 2:4] = base[2:, 2:4]-np.eye(2)
    rates[HEAVY] = load['slope']
    rates[LIGHT] = load['light']
    return base, np.concatenate([DT*rates, rates], axis=1)


def gains(transitions):
    """The same upright objective as Gravity Lab, for arbitrary local dynamics."""
    a, b = transitions[..., :4], transitions[..., 4]
    at = a.swapaxes(-1, -2)
    q = np.diag([60., 35., .8, .6])
    p = q
    for _ in range(141):
        pb = (p@b[..., None])[..., 0]
        den = .03+(b*pb).sum(-1)
        v = (at@pb[..., None])[..., 0]
        gain = -v/den[..., None]
        p = q+at@p@a+v[..., :, None]*gain[..., None, :]
        p = .5*(p+p.swapaxes(-1, -2))
    return gain


class Bank:
    def __init__(self, model, load):
        self.base, self.delta = maps(model['rig'], load)
        # Compute the local feedback once per 0.05 increment. Do not let
        # the gain blow up near the weak positive field boundary.
        axis = np.arange(-53, 37)/20.
        scales = np.clip(axis[None, :], np.r_[0., LOW][:, None], np.r_[0., HIGH][:, None])
        scales[FIELD, (axis > -1.) & (axis < -.8)] = -.8
        self.table = gains(self.base+self.delta[:, None]*scales[..., None, None])
        self.table[NORMAL] = model['rig']['gain'][-1]
        # Representative maps for planning. Neither trial parameters nor
        # the actual intervention time are available to the planner.
        representative = self.base+self.delta[:5]*np.array([0., -.45, -.32, 1.1, 1.])[:, None, None]
        self.taps = identify_probe.plan(representative, gains(representative))

    def feedback(self, kind, offset):
        pos = np.clip(53+20*offset, 0, self.table.shape[1]-1)
        low = np.floor(pos).astype(int)
        high = np.minimum(low+1, self.table.shape[1]-1)
        mix = (pos-low)[:, None]
        return self.table[kind, low]*(1.-mix)+self.table[kind, high]*mix


def precision(base, width):
    """Whiten position residuals sharing frames in adjacent second differences."""
    absolute = np.array([[1., 0.], [1., 1.]])
    joint = np.linalg.inv(absolute)
    r = absolute@base[2:, 2:4]@joint
    q = absolute@base[:2, :2]@joint
    d = np.zeros((2*width, 2*width+4))
    for t in range(width):
        d[2*t:2*t+2, 2*t:2*t+6] = np.column_stack([r, -q-r, np.eye(2)])
    return np.linalg.inv(d@d.T+.001*np.eye(2*width))


class Tracker:
    def __init__(self, bank, n, width=30):
        self.width = width
        self.filters = [(k, precision(bank.base, k)) for k in (8, 13, width)]
        self.bank = bank
        self.history = np.zeros((n, width, 2, 6))
        self.kind = np.zeros(n, int)
        self.offset = np.zeros(n)
        self.pending = self.kind.copy()
        self.streak = self.kind.copy()
        self.count = self.kind.copy()
        self.pending_sign = self.kind.copy()
        self.previous = self.last = None

    def observe(self, pose, command, rig):
        if self.previous is not None:
            state = np.column_stack([self.last, av.wrap(self.last-self.previous)/DT])
            predicted = bridge_rig.predict(rig, state, command)
            local = np.column_stack([error(state), command])
            x = local@self.bank.delta[1:, :2].reshape(-1, 5).T
            x = x.reshape(-1, 5, 2).cumsum(-1)
            residual = av.absolute(av.wrap(pose-predicted[:, :2]))
            self.history[:, :-1] = self.history[:, 1:]
            self.history[:, -1, :, :5] = x.swapaxes(1, 2)
            self.history[:, -1, :, 5] = residual
            # A single impulse should not count as a persistent force change.
            bad = abs(residual).max(1) > .012
            self.count = np.where(bad, 0, self.count+1)
            self.update()
        self.previous, self.last = self.last, pose

    def update(self):
        n = len(self.kind)
        idx = np.arange(n)
        select = np.full(n, -1)
        target = np.zeros(n)
        # Prefer the longest history that actually fits. A window straddling a
        # switch can appear to favor a third cause while explaining little.
        for width, weight in self.filters:
            h = self.history[:, -width:].reshape(n, -1, 6)
            x, y = h[..., :5], h[..., 5:]
            weighted = weight@h
            info = np.maximum((weighted[..., :5]*x).sum(1), 1.e-18)
            dot = (weighted[..., :5]*y).sum(1)
            baseline = (weighted[..., 5]*y[..., 0]).sum(1)/SIGMA**2
            offsets = np.clip(dot/info, LOW, HIGH)
            evidence = (2*dot-offsets*info)*offsets/SIGMA**2
            order = evidence.argsort(axis=1)
            win = order[:, -1]
            score = evidence[idx, win]
            gap = score-evidence[idx, order[:, -2]]
            fitted = offsets[idx, win]
            ready = (self.count >= width) & (baseline-score < 2*width+9*np.sqrt(width))
            # A positive field change can imitate motor and drag transients.
            # Wait for a full probe cycle unless evidence favors a reversal.
            urgent = (win == 0) & (fitted < -1.30)
            change = (ready & ((width >= 13) | urgent) & (score > 28.) & (gap > 12.)
                      & (abs(fitted) > np.array([.20, .09, .17, .15, .15])[win]))
            # Weak evidence for *every* change may just mean the body is still.
            # Require evidence against our current adjustment before retiring it.
            prior = np.maximum(0, self.kind-1)
            fit = (2*dot[idx, prior]-info[idx, prior]*self.offset)*self.offset/SIGMA**2
            normal = ready & (score < 10.) & (width >= 13) & (fit < -6.)
            select[normal] = NORMAL
            select[change] = win[change]+1
            target[change] = fitted[change]
        sign = np.where(select > 0, np.sign(target), 0)
        repeat = (self.pending == select) & (sign == self.pending_sign)
        self.streak = np.where(repeat, self.streak+1, 1)
        self.pending_sign = sign
        self.pending = select
        threshold = np.where((select == FIELD) & (target < -1.3), 4,
                             np.where(select == NORMAL, 3, 6))
        new = (select != self.kind) & (select >= 0) & (self.streak >= threshold)
        self.kind[new] = select[new]
        self.offset[new] = np.where(select[new] == 0, 0., target[new])
        update = (select == self.kind) & (self.kind != 0) & ~new
        self.offset[update] += .18*(target-self.offset)[update]


class Batch:
    """Each batch row controls one independent sensor stream."""
    def __init__(self, model, bank, count=1, probe='selected', horizon=None):
        self.model = model
        self.bank = bank
        self.rig = model['rig']
        self.tracker = Tracker(bank, count)
        self.tick = 0
        self.u = np.zeros(count)
        self.tap = np.zeros(count)
        self.probe = probe
        self.horizon = horizon
        self.template = np.zeros((count, 12))
        if probe not in ('selected', 'fixed', 'none'):
            raise ValueError('Unknown probe')

    @property
    def cause(self):
        return CAUSE[self.tracker.kind]

    @property
    def scale(self):
        return np.where(self.tracker.kind == LIGHT, 1-self.tracker.offset, 1+self.tracker.offset)

    def act(self, frames, audio=None):
        pose = av.joints(av_camera.observe(self.model['camera'], frames))
        return self.decide(pose, audio)

    def decide(self, pose, audio=None):
        t = self.tick
        if t >= T:
            self.tracker.observe(pose, self.u, self.rig)
        kind, offset = self.tracker.kind, self.tracker.offset
        if not t:
            self.estimate = np.column_stack((pose, np.zeros_like(pose)))
        else:
            z = self.estimate
            self.estimate = bridge_rig.predict(self.rig, z, self.u)
            if t >= T:
                h = np.column_stack([error(z), self.u])
                self.estimate += offset[:, None]*(self.bank.delta[kind]@h[..., None])[..., 0]
            if audio is not None:
                change = av.features(audio) @ self.model['ear']['weights']
                self.estimate += np.column_stack((DT*change, change))
            innovation = av.wrap(pose-self.estimate[:, :2])
            beta = np.where(abs(innovation).max(axis=1)>.003, .88, .25)
            self.estimate[:, :2] += .82*innovation
            self.estimate[:, 2:] += (beta/DT)[:, None]*innovation
        if t < T:
            self.u = av.command(self.model, self.estimate, t)
        else:
            desired = (self.bank.feedback(kind, offset)*error(self.estimate)).sum(axis=1)
            if t % 12 == 0:
                # A partial final block gets the fixed impulse in both arms.
                complete = self.horizon is None or t+12 <= self.horizon
                if self.probe == 'selected' and complete:
                    self.template = self.bank.taps[self.cause]
                elif self.probe != 'none':
                    self.template.fill(0.)
                    self.template[:, 0] = 1.5
            self.tap = (-1)**(t//12)*self.template[:, t % 12]
            self.u = gravity_model.grid(desired+self.tap)
        self.tick += 1
        return self.u
