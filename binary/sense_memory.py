"""Fit binary recurrent features and a compact readout from end-of-episode outcomes."""
from itertools import product

import numpy as np

from logic_rules import fit, masks

UPDATES = tuple(range(16))
LAST = 10


def check(events):
    e = np.asarray(events)
    if e.ndim != 3 or e.dtype.kind not in 'uib' or not e.size or e.min() < 0 or e.max() > 2:
        raise ValueError('Expected a batch of sequences of silent, zero or one events')
    return e.astype(np.uint8, copy=False)


def update(state, events, programs):
    """Programs are (channel, 4-bit table). Silence holds a bit unchanged."""
    events = check(events)
    state = np.asarray(state)
    if state.shape != (len(events),len(programs)) or not np.isin(state,[0,1]).all():
        raise ValueError('Invalid initial memory')
    if not programs:
        return state.copy()
    channels, codes = np.array(programs, dtype=np.int32).T
    if (channels < 0).any() or channels.max() >= events.shape[2] or codes.min() < 0 or codes.max() > 15:
        raise ValueError('Invalid channel or update')
    state = state.astype(np.uint8)
    codes = codes.astype(np.uint8)
    for frame in events.transpose(1,0,2):
        symbol = frame[:,channels]
        pos = state*2 + (symbol == 2)
        state = np.where(symbol == 0, state, (codes >> pos) & 1)
    return state


def features(events, allowed, codes):
    """Merge training-equivalent columns, remembering *every* tied program."""
    programs = list(product(allowed, codes))
    if not programs:
        raise ValueError('Provide at least one channel and one update')
    values = update(np.zeros((len(events),len(programs)), np.uint8), events, programs)
    orientation = values[0]
    canonical = values ^ orientation
    groups = {}
    for i, key in enumerate(masks(canonical)):
        if key:
            groups.setdefault(key,[]).append(i)
    reps = [g[0] for g in groups.values()]
    alternatives = [[[int(programs[i][0]),int(programs[i][1]),int(orientation[i])] for i in g]
                    for g in groups.values()]
    return canonical[:,reps], alternatives


def train(events, outcomes, allowed=None, codes=UPDATES, mode='exact', width=3):
    """Only sensor events and final outcomes enter learning. No modality tags."""
    events = check(events)
    if allowed is None:
        allowed = range(events.shape[2])
    x, alternatives = features(events, allowed, codes)
    # The constant permits fitting a prior even when all candidate columns coincide.
    if not x.shape[1]:
        x = np.zeros((len(events),1), np.uint8)
        width = 0
    model = fit(x, outcomes, width=min(width,x.shape[1]), mode=mode)
    used = sorted({k for choices in model['rules'] for keys, _ in choices for k in keys})
    mapping = {k:i for i,k in enumerate(used)}
    rules = [[[[mapping[k] for k in keys], table] for keys, table in choices]
             for choices in model['rules']]
    return dict(channels=events.shape[2], candidates=len(alternatives),
                groups=[alternatives[k] for k in used], rules=rules)


def programs(model):
    return [r[:2] for g in model['groups'] for r in g]


def remember(model, events, state=None):
    events = check(events)
    if events.shape[-1] != model['channels']:
        raise ValueError('Wrong number of channels')
    bank = programs(model)
    if state is None:
        state = np.zeros((len(events), len(bank)), dtype=np.uint8)
    return update(state, events, bank)


def readout(model, state):
    """Return a bit only if every surviving explanation gives the same answer."""
    state = np.asarray(state)
    if state.ndim != 2 or state.shape[1] != len(programs(model)) or not np.isin(state,[0,1]).all():
        raise ValueError('Wrong state')
    values = []
    first = 0
    for g in model['groups']:
        signs = np.array([p[2] for p in g], dtype=np.uint8)
        column = state[:, first:first+len(g)] ^ signs
        values.append(np.where(column.min(1) == column.max(1), column[:,0], -1).astype(np.int8))
        first += len(g)
    answers = np.full((len(state),len(model['rules'])), -1, dtype=np.int8)
    for j, choices in enumerate(model['rules']):
        for i, (keys, table) in enumerate(choices):
            # Keep an answer when an ambiguous input cannot affect it.
            options = np.asarray(table, dtype=np.int8)[None,:].repeat(len(state),axis=0)
            for key in keys:
                a,b = np.split(options, 2, axis=1)
                v = values[key][:,None]
                options = np.where((v == 0) | (a == b), a, np.where(v == 1, b, -1))
            y = options[:,0]
            if i == 0:
                answers[:,j] = y
            else:
                answers[y != answers[:,j],j] = -1
    return answers


def predict(model, events):
    return readout(model,remember(model,events))
