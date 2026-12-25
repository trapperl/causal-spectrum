"""A shared history predictor and action selector with two learned response models.

Only requested commands, forecasts and the next sensor reading enter observe().
No plant, switch wiring, intervention tape or simulator state is needed here.
"""
import json
from pathlib import Path

import numpy as np

import bridge_rig
import world_model

DEPTH = 8
BASE = 3**DEPTH
Q = 4096
UNKNOWN = 2
TORQUE = np.arange(-20, 21)
BITS = np.array([i.bit_count() for i in range(16)])
BUTTONS = np.arange(4)
MODES = ('none', 'persist', 'rate', 'shuffle', 'other', 'local', 'shared', 'more', 'oracle')


def fit_lamps(x, y):
    """Freeze the 010 Walsh model and compile its forward predictions."""
    m = world_model.fit(x, y)
    ctx = np.broadcast_to(np.arange(256), (1, 4, 256))
    table = world_model.predict(m, ctx)[0].T.reshape(16, 16, 4)
    return dict(walsh=json.loads(world_model.dumps(m)), table=table.tolist())


def counts(symbols):
    """Count next outcomes for every suffix, skipping ambiguous labels."""
    context = BASE-1
    record = {}
    for symbol in symbols:
        if symbol not in (0, 1, UNKNOWN):
            raise ValueError('Invalid response evidence')
        if symbol != UNKNOWN:
            for k in range(DEPTH+1):
                key = str(3**k+context % (3**k))
                record.setdefault(key, [0, 0])[int(symbol)] += 1
        context = (3*context+int(symbol)) % BASE
    return record


def combine(*records):
    out = {}
    for record in records:
        for key, (a, b) in record.items():
            prev = out.setdefault(key, [0, 0])
            prev[0] += a
            prev[1] += b
    return out


def compile_prob(record, depth=DEPTH):
    """Smooth the empirical reversal rate with two votes from a shorter context."""
    p = np.full(BASE, Q//2, np.int64)
    contexts = np.arange(BASE)
    for k in range(depth+1):
        n = 3**k
        rows = np.array([record.get(str(i+n), (0, 0)) for i in range(n)])
        a, b = rows[contexts % n].T
        p = (b*Q+2*p+(a+b+2)//2)//(a+b+2)
    return p


def tables(records, kind):
    if kind not in ('rig', 'lamps'):
        raise ValueError('No such observation adapter')
    peer = 'lamps' if kind == 'rig' else 'rig'
    here, other = records[kind], records[peer]
    return dict(shared=compile_prob(records['shared']), other=compile_prob(other['first']),
                local=compile_prob(here['first']), more=compile_prob(combine(here['first'], here['second'])),
                rate=compile_prob(other['first'], 0), shuffle=compile_prob(other['shuffled']),
                none=np.zeros(BASE, np.int64), persist=(np.arange(BASE) % 3 == 1)*Q)


def evidence(errors):
    """Equal errors carry no information about which command took effect."""
    a, b = np.moveaxis(np.asarray(errors), -1, 0)
    return np.where(a == b, UNKNOWN, (b < a).astype(np.int64))


def advance(context, observed):
    return (context*3+observed) % BASE


def choose(loss, inverse, p):
    """One decision rule, with one row per legal action and its alternative."""
    if np.any((p < 0) | (p > Q)):
        raise ValueError('Probability outside the common fixed-point range')
    weighted = loss*(Q-p[..., None])+loss[..., inverse]*p[..., None]
    return np.argmin(weighted, axis=-1)


def cost_rig(rig, z, t):
    wish = np.clip(bridge_rig.desired(rig, z, t), -5., 5.)
    requested = np.floor(wish*8192+.5).astype(np.int64)
    return np.abs(TORQUE*2048-requested[..., None])


def cost_lamps(table, state, setting, goal, remaining):
    predicted = table[setting, state]
    if remaining == 2:
        # Score each first press by the best nominal continuation.
        pairs = table[setting[..., None], predicted]
        return BITS[pairs ^ goal[..., None, None]].min(axis=-1)
    if remaining != 1:
        raise ValueError('One or two presses required')
    return BITS[predicted ^ goal[..., None]]


def forecast(model, kind, observation, action, setting=None):
    """Predict the two possible responses to the selected command."""
    if kind == 'rig':
        return bridge_rig.predict(model['rig'], observation[..., None, :],
                                  np.stack((action, -action), axis=-1))
    if kind != 'lamps':
        raise ValueError('Unknown plant')
    return np.asarray(model['lamps']['table'])[setting[..., None], observation[..., None],
                                              np.stack((action, action ^ 1), axis=-1)]


def errors(kind, forecasts, outcome):
    if kind == 'rig':
        residual = forecasts[..., 2:]-outcome[..., None, 2:]
        return np.sum(residual**2, axis=-1)
    return BITS[forecasts ^ outcome[..., None]]


class Controller:
    """Many concurrent sessions, one shared trained table and real-time interface."""
    def __init__(self, model):
        self.model = model
        self.lamps = np.asarray(model['lamps']['table'])
        self.shared = compile_prob(model['memory']['shared'])

    def start(self, kind, shape=(), modes=('shared',)):
        if kind not in ('rig', 'lamps'):
            raise ValueError('Unknown environment')
        self.kind = kind
        self.modes = modes
        if modes == ('shared',):
            self.values = self.shared[None, :]
        else:
            all_tables = tables(self.model['memory'], kind)
            self.values = np.stack([all_tables['none' if m == 'oracle' else m] for m in modes])
        self.context = np.full((len(modes), *shape), BASE-1, dtype=np.int64)
        self.pending = None
        self.last_clear = np.zeros_like(self.context)
        return self

    def act(self, observation, goal, *, setting=None, oracle=None):
        """Pass a trajectory index for swing tracking or a (lamp mask, presses) goal."""
        if self.pending is not None:
            raise ValueError('Observe the previous outcome first')
        p = self._probability(oracle)
        if self.kind == 'rig':
            loss = cost_rig(self.model['rig'], observation, goal)
            action = TORQUE[choose(loss, slice(None, None, -1), p)]/4.
        else:
            loss = cost_lamps(self.lamps, observation, setting, *goal)
            action = choose(loss, BUTTONS ^ 1, p)
        self.pending = forecast(self.model, self.kind, observation, action, setting)
        return action, p

    def _probability(self, oracle):
        p = np.take_along_axis(self.values, self.context.reshape(len(self.modes), -1), 1)
        p = p.reshape(self.context.shape)
        if 'persist' in self.modes:
            i = self.modes.index('persist')
            p[i] = self.last_clear[i]*Q
        if 'oracle' in self.modes:
            # The scoring-only ceiling gets current wiring, never future wiring.
            if oracle is None:
                raise ValueError('Oracle comparator needs its own input')
            p[self.modes.index('oracle')] = np.asarray(oracle, np.int64)*Q
        elif oracle is not None:
            raise ValueError('Ordinary policies cannot receive hidden labels')
        return p

    def observe(self, outcome):
        if self.pending is None:
            raise ValueError('No pending action')
        symbol = evidence(errors(self.kind, self.pending, outcome))
        self.last_clear = np.where(symbol == UNKNOWN, self.last_clear, symbol)
        self.context = advance(self.context, symbol)
        self.pending = None
        return symbol

    def decide(self, state, goal, *, setting=None):
        """A single live command for an externally supplied sensor reading."""
        if self.context.shape != (1,):
            raise ValueError('Call start(kind) for one live stream')
        obs = np.asarray([state])
        if self.kind == 'lamps':
            target, left = goal
            if any(type(x) is not int or not 0 <= x < 16 for x in (state, setting, target)):
                raise ValueError('Expected four-bit lamp, switch and goal settings')
            goal, setting = (np.array([target]), left), np.array([setting])
        elif obs.shape != (1, 4) or not np.isfinite(obs).all():
            raise ValueError('Expected four sensor values')
        cmd, p = self.act(obs, goal, setting=setting)
        return dict(command=cmd[0].item(), probability=p[0].item()/Q,
                    predictions=self.pending[0].tolist())

    def update(self, outcome):
        """Close the current decision with a reading, without a wiring label."""
        if self.context.shape != (1,):
            raise ValueError('Expected a single live stream')
        obs = np.asarray([outcome])
        if self.kind == 'lamps':
            if type(outcome) is not int or not 0 <= outcome < 16:
                raise ValueError('Expected four lamps')
        elif obs.shape != (1, 4) or not np.isfinite(obs).all():
            raise ValueError('Expected four sensor values')
        observed = self.observe(obs)[0]
        return None if observed == UNKNOWN else int(observed)

    def dumps(self):
        return json.dumps(self.model, allow_nan=False, sort_keys=True, separators=(',', ':'))

    @classmethod
    def load(cls, path):
        obj = json.loads(Path(path).read_text())
        mem = obj['memory']
        if combine(mem['rig']['first'], mem['lamps']['first']) != mem['shared']:
            raise ValueError('Shared counts disagree with training records')
        return cls(obj)
