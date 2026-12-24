"""109. Infer and extrapolate a moving field of hidden row rules on the CPU."""
from hashlib import sha256
from pathlib import Path

import numpy as np

import extend_inputs as grid
import next_hidden
import reach_branch as graph
import scope_state as state
import shared_run


N, WATCH, HORIZON = 64, 8, 64
SPEEDS = (0, -1, 1, -2, 2, -3, 3, -4, 4)
METHODS = ('drift', 'frozen', 'reverse', 'known')
FIELDS = ('crossing', 'within', 'boundary', 'interior', 'terminal')
# The two variable links occupy these otherwise unused columns of the 102 graph.
INCOMING, OUTGOING = 0, 1


def _check(ok):
    if not ok:
        raise ValueError('Invalid drift evidence')


def _deps():
    return {Path(m.__file__).name:sha256(Path(m.__file__).read_bytes()).hexdigest()
            for m in (state, state.scope_coverage)}


def _draw(s):
    rng = np.random.default_rng([s, 109001])
    speed = int(rng.choice([-3, -2, -1, 1, 2, 3]))
    lengths = 4+rng.multinomial(16, np.full(12, 1/12))
    while True:
        types = rng.permutation(np.repeat([-1, 0, 1], 4))
        if (types != np.roll(types, 1)).all():
            break
    bands = np.roll(np.repeat(types, lengths), rng.integers(N)).astype('i1')
    return speed, np.stack([-bands, bands])


def _public(s):
    rng = np.random.default_rng([s, 109002])
    bits = rng.integers(2, size=WATCH//2, dtype='u1')
    actions = np.column_stack([bits, 1-bits]).ravel()
    bits = rng.integers(2, size=HORIZON, dtype='u1')
    return (grid._scenes(s, 109003, 1)[0], actions, grid._scenes(s, 109004, 1)[0],
            np.column_stack([bits, 1-bits]))


def _reference(frame, dx):
    """Scorer only. Each departure row sends to a distinct next row."""
    out = frame.copy()
    moves = np.zeros_like(frame, bool)
    for k in (-1, 0, 1):
        free = np.roll(frame == 0, (-1, -k), axis=(-2, -1))
        take = (frame == 1) & free & (dx[..., None] == k)
        out[take] = 0
        out[np.roll(take, (1, k), axis=(-2, -1))] = 1
        moves |= take
    return out, moves


def _watch(frame, actions, speed, field):
    frames = [frame]
    for t, bit in enumerate(actions):
        frames.append(_reference(frames[-1], np.roll(field[bit], speed*t))[0])
    return np.stack(frames)


def infer(frames, actions):
    """Align observed changes in coordinates moving at each candidate speed.

    Match departures and arrivals. A single observation may permit ties. Use
    independent tables for each command, with no prescribed sign relationship.
    """
    _check(frames.shape == (WATCH+1, N, N) and set(actions) == {0, 1})
    lost = (frames[:-1] == 1) & (frames[1:] == 0)
    gained = (frames[:-1] == 0) & (frames[1:] == 1)
    votes = np.stack([(lost & np.roll(gained, (-1, -k), axis=(1, 2))).sum(2)
                      for k in (-1, 0, 1)], axis=2)
    scores, fields = [], []
    for v in SPEEDS:
        total = np.zeros((2, N, 3), dtype='i4')
        for t, bit in enumerate(actions):
            total[bit] += np.roll(votes[t], -v*t, axis=0)
        scores.append(int(total.max(2).sum()))
        fields.append((total.argmax(2)-1).astype('i1'))
    best = int(np.argmax(scores))
    return SPEEDS[best], fields[best], scores


def _links(frame, dx):
    """Two candidate neighbors per cell. The graph learns which values matter."""
    x = np.arange(N)
    source = np.take_along_axis(frame, (x-dx[..., None]) % N, axis=-1)
    below = np.roll(frame, -1, axis=-2)
    target = np.take_along_axis(below, (x+dx[..., None]) % N, axis=-1)
    return np.roll(source, 1, axis=-2), target


def _fit(frames, actions, s):
    velocity, field, scores = infer(frames, actions)
    dx = np.stack([np.roll(field[a], velocity*t) for t, a in enumerate(actions)])
    src, dst = _links(frames[:-1], dx)
    x = np.zeros((WATCH*N*N, grid.CMD+1), 'u1')
    x[:, INCOMING], x[:, OUTGOING] = src.ravel(), dst.ravel()
    x[:, grid.MIDDLE] = frames[:-1].ravel()
    x[:, grid.CMD] = np.repeat(actions, N*N)
    model = state.fit(x, frames[1:].ravel(), s, 'both')
    return model, field, velocity, scores


def _predict(model, initial, commands, field, speed):
    frame = np.repeat(initial[None], 2, axis=0)
    path = [frame]
    for t, bits in enumerate(commands):
        dx = np.roll(field, speed*t, axis=1)[bits]
        src, dst = _links(frame, dx)
        obs = {INCOMING:src, OUTGOING:dst, grid.MIDDLE:frame, grid.CMD:bits[:, None, None]}
        frame = np.broadcast_to(graph.apply(model, obs.__getitem__), frame.shape)
        path.append(frame)
    path = np.stack(path)
    path.setflags(write=False)
    return path


def _lock(model, initial, commands, field, velocity):
    last = np.roll(field, velocity*(WATCH-1), axis=1)
    return {k:_predict(model, initial, commands, np.roll(last, v, axis=1), v)
            for k, v in zip(METHODS[:3], (velocity, 0, -velocity), strict=True)}


def _reveal(test, commands, field, speed):
    frames = [np.repeat(test[None], 2, axis=0)]
    moves, offsets = [], []
    for t, bits in enumerate(commands):
        dx = np.roll(field, speed*(WATCH+t), axis=1)[bits]
        frame, active = _reference(frames[-1], dx)
        frames.append(frame)
        moves.append(active)
        offsets.append(dx)
    return np.stack(frames), np.stack(moves), np.stack(offsets)


def _measure(truth, moving, dx, pred):
    good = pred == truth
    endpoints = good[1:] & good[:-1]
    _, landing = _links(endpoints, dx)
    crossed = dx != np.roll(dx, -1, axis=-1)
    boundary = (crossed | np.roll(crossed, 1, axis=-1))[..., None]
    active = truth[1:] != truth[:-1]
    union = active | (pred[1:] != pred[:-1])
    exact_move = moving & endpoints & landing
    counts = []
    for mask in (crossed[..., None], ~crossed[..., None]):
        counts.append([int((exact_move & mask).sum()), int((moving & mask).sum())])
    for mask in (boundary, ~boundary):
        counts.append([int((active & endpoints & mask).sum()), int((union & mask).sum())])
    counts.append([int((active[-1] & endpoints[-1]).sum()), int(union[-1].sum())])
    return dict(counts=counts, errors=(~good).sum((0, 2, 3)).tolist(), forecast=grid._hash(pred))


def _trial(s):
    speed, true = _draw(s)
    start, actions, test, commands = _public(s)
    frames = _watch(start, actions, speed, true)
    model, field, velocity, scores = _fit(frames, actions, s)
    fixed = _lock(model, test, commands, field, velocity)
    # The isolated diagnostic shares the fitted graph but receives the true routes.
    fixed['known'] = _predict(model, test, commands, np.roll(true, speed*WATCH, axis=1), speed)
    truth, moves, dx = _reveal(test, commands, true, speed)
    return dict(speed=speed, estimate=velocity, alignment=scores, field=field.tolist(),
                model=dict(root=model[0], nodes=model[1].tolist()), activity=int(2*moves.sum()),
                input_sha256=grid._hash(frames, actions, test, commands), truth_sha256=grid._hash(truth),
                matched=int((field == true).sum()),
                results={k:_measure(truth, moves, dx, p) for k, p in fixed.items()})


def _stats(worlds):
    n = len(worlds)
    totals, values = {}, {}
    for k in METHODS:
        entries = [w['results'][k] for w in worlds]
        counts = np.array([e['counts'] for e in entries])
        wrong = np.array([e['errors'] for e in entries])
        _check(counts.shape == (n, len(FIELDS), 2) and counts.dtype.kind == 'i'
               and wrong.shape == (n, 2) and wrong.dtype.kind == 'i'
               and 0 <= wrong.min() <= wrong.max() <= N*N*HORIZON)
        hit, den = counts.transpose(2, 0, 1)
        _check((den > 0).all() and (hit >= 0).all() and (hit <= den).all()
               and (den[:, 4] <= 2*N*N).all() and (den <= 2*N*N*HORIZON).all()
               and np.array_equal(den[:, :2].sum(1)*2, [w['activity'] for w in worlds]))
        if k == 'drift':
            exposure = den[:, :2]
        _check(np.array_equal(den[:, :2], exposure))
        values[k] = {name:a for name, a in zip(FIELDS, (hit/den).T, strict=True)}
        values[k]['paths'] = (wrong == 0).mean(1)
        totals[k] = {name:float(a.mean()) for name, a in values[k].items()}
        totals[k]['exact_paths'] = int((wrong == 0).sum())
    gains = {k:{name:next_hidden._paired(v-values[k][name])
                for name, v in values['drift'].items()} for k in METHODS[1:]}
    recovered = sum(w['speed'] == w['estimate'] for w in worlds)
    match = sum(w['matched'] for w in worlds)/(n*2*N)
    activity = float(exposure.sum()/(n*N*N*HORIZON))
    motion = totals['drift']
    gate = dict(exposure=activity >= .05 and int(exposure[:, 0].min()) >= 100,
                speed=recovered >= .90*n,
                crossing=min(motion[k] for k in FIELDS[:4]) >= .95,
                forecast=motion['terminal'] >= .95 and motion['paths'] >= .80,
                gains=all(gains[k][m]['supported'] for k in ('frozen','reverse')
                          for m in ('crossing','terminal')))
    gate['passed'] = all(gate.values())
    return dict(recovered=recovered, route_fraction=match, activity=activity,
                crossings=int(exposure[:, 0].sum()), within=int(exposure[:, 1].sum()),
                summary=totals, paired=gains, decision=gate)


def run(seed, pilot=False):
    worlds = [_trial(seed+i) for i in range(3 if pilot else 24)]
    return dict(seed=seed, pilot=pilot, worlds=worlds, dependencies=_deps(),
                digest=shared_run.digest(worlds), **_stats(worlds))


def verify(r):
    worlds = r['worlds']
    _check(len(worlds) == (3 if r['pilot'] else 24) and r['dependencies'] == _deps()
           and r['digest'] == shared_run.digest(worlds))
    for i, w in enumerate(worlds):
        s = r['seed']+i
        speed, true = _draw(s)
        start, actions, test, cmds = _public(s)
        frames = _watch(start, actions, speed, true)
        v, field, scores = infer(frames, actions)
        _check((speed,v,scores,field.tolist()) == (w['speed'],w['estimate'],w['alignment'],w['field'])
               and w['matched'] == int((field == true).sum())
               and w['input_sha256'] == grid._hash(frames, actions, test, cmds)
               and set(w['results']) == set(METHODS))
        e = w['model']
        _check(0 <= e['root'] < len(e['nodes'])+3)
        for j, (q,*edges) in enumerate(e['nodes']):
            _check(q in (grid.CMD, grid.MIDDLE, INCOMING, OUTGOING)
                   and len(edges) == 3 and 0 <= min(edges) <= max(edges) < j+3)
        model = e['root'], np.asarray(e['nodes'],dtype='<u2')
        fixed = _lock(model, test, cmds, field, v)
        fixed['known'] = _predict(model, test, cmds, np.roll(true, speed*WATCH, axis=1), speed)
        truth, moves, dx = _reveal(test, cmds, true, speed)
        _check(w['truth_sha256'] == grid._hash(truth) and w['activity'] == int(2*moves.sum()))
        for k,p in fixed.items():
            _check(_measure(truth, moves, dx, p) == w['results'][k])
    for k,v in _stats(worlds).items():
        _check(r[k] == v)
