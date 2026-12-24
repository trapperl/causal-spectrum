"""098. Infer an unknown jump from sparse paired observations, then run open loop."""
import re

import numpy as np

import extend_inputs as jump
import lag_core
import lag_sand
import next_hidden
import shared_run


EXPOSURES = (1, 2, 4, 8)
METHODS = ('one', 'two', 'four', 'eight', 'other')
STEPS = (1, 2, 4, 8, 16, 32)
CELLS = jump.SIDE**2
STRIDES = tuple((y, x) for y in range(4) for x in range(-3, 4)
                if (y > 0 or x > 0) and (y, x) not in jump.VECTORS)


def _check(ok, name):
    if not ok:
        raise ValueError('Invalid hidden jump ' + name)


def _world(seed, i):
    # Sample with replacement across worlds. Each control law differs from
    # its target, and no learner or control shares data with another world.
    rng = np.random.default_rng([seed, 98001, i])
    a, b = rng.choice(len(STRIDES), 2, replace=False)
    first = int(rng.integers(2))
    actions = rng.integers(2, size=STEPS[-1], dtype='u1')
    actions[0] = first
    commands = np.stack((actions, 1-actions), axis=1)
    return STRIDES[a], STRIDES[b], commands


def fit(x, y, seed):
    """Observe rows only. Preserve 095's matched-pair selection when available."""
    n = len(y)//CELLS
    _check(n in EXPOSURES and len(x) == len(y) == n*CELLS, 'training size')
    rows = slice(None) if n == 1 else jump._sample(seed, 0, n//2)
    ex = lag_core.Experiment('cpu')
    cols = list(map(int, ex.select(x[rows], y[rows], 10, seed)))
    voter = ex.fit('jump', x, y, lag_sand._groups(cols), 3)
    # Enumerate every ternary key. Unselected inputs cannot affect a vote.
    query = np.zeros((3**10, jump.CMD+1), 'u1')
    keys = np.arange(len(query))
    for j in reversed(cols):
        query[:, j] = keys % 3
        keys //= 3
    lut = voter.predict(query)
    lut.setflags(write=False)
    m = ex.records['jump']
    record = dict(selected=cols, model_bytes=m['stored_bytes'], model_sha256=m['model']['sha256'],
                  table_sha256=jump._hash(lut))
    return (tuple(cols), lut), record


def forecast(rule, board, commands):
    """Start each plan at the same scene. Subsequent inputs are predictions."""
    cols, lut = rule
    frame = np.broadcast_to(board, (commands.shape[1], *board.shape))
    path = np.empty((*commands.shape, *board.shape), 'u1')
    for t, cmd in enumerate(commands):
        key = np.zeros(frame.shape, np.int32)
        for j in cols:
            key *= 3
            if j == jump.CMD:
                key += cmd[:, None, None]
            else:
                y, x = divmod(j, jump.WIDTH)
                key += np.roll(frame, (jump.RADIUS-y, jump.RADIUS-x), axis=(1, 2))
        path[t] = lut[key]
        frame = path[t]
    path.setflags(write=False)
    return path


def _truth(board, commands, stride):
    frame = np.broadcast_to(board, (commands.shape[1], *board.shape))
    path = []
    for cmd in commands:
        frame = jump._reference(frame, cmd, stride)
        path.append(frame)
    return np.stack(path)


def _counts(board, truth, pred):
    sensitive = truth[0, 0] != truth[0, 1]
    right = pred == truth
    tests = np.stack([right[0, 0], right[0, 1], right[0].all(0)])
    hits = (tests & sensitive).sum((1, 2))
    motion = []
    for t in STEPS:
        x, p = (board, board) if t == 1 else (truth[t-2], pred[t-2])
        changed = x != truth[t-1]
        correct = (x == p) & right[t-1]
        # A change needs both the departure state and final state correct.
        motion.append([int(a.sum()) for a in (changed, changed & correct,
                                              changed | (p != pred[t-1]), ~right[t-1])])
    return dict(sensitive=int(sensitive.sum()), hits=hits.tolist(), motion=motion,
                exact_paths=int(right.all((0, 2, 3)).sum()))


def _trial(seed, i):
    stride, other, commands = _world(seed, i)
    scenes = jump._scenes([seed, i], 98002, 4)
    boards, cmd = jump._paired(scenes)
    cmd ^= commands[0, 0]
    x = jump._window(boards, cmd)
    y = jump._reference(boards, cmd, stride)
    alternative = jump._reference(boards, cmd, other)
    rules, records = [], {}
    for name, k in zip(METHODS, (*EXPOSURES, 8), strict=True):
        # Identical selector seed for each exposure level and the control.
        labels = alternative if name == 'other' else y
        rule, records[name] = fit(x[:k*CELLS], labels[:k].ravel(), seed+i)
        rules.append(rule)
    board = jump._scenes([seed, i], 98003, 1)[0]
    _check(len({jump._hash(b) for b in [*scenes, board]}) == 5, 'duplicate scene')
    forecasts = [forecast(rule, board, commands) for rule in rules]
    # No transfer label is generated until all plans have been committed.
    truth = _truth(board, commands, stride)
    for name, pred in zip(METHODS, forecasts, strict=True):
        records[name].update(_counts(board, truth, pred), forecast_sha256=jump._hash(pred))
    return dict(stride=list(stride), other=list(other), first=int(commands[0, 0]),
                training_sha256=jump._hash(boards, cmd, y, alternative),
                test_sha256=jump._hash(board, commands), truth_sha256=jump._hash(truth),
                results=records)


def _stats(worlds):
    n = len(worlds)
    curves, scores = {}, {}
    for name in METHODS:
        data = [w['results'][name] for w in worlds]
        recovered = sum(set(jump._oracle(w['stride'])).issubset(d['selected'])
                        for w, d in zip(worlds, data, strict=True))
        sensitive = np.array([d['sensitive'] for d in data])
        hits = np.array([d['hits'] for d in data])
        motion = np.array([d['motion'] for d in data])
        _check(hits.shape == (n, 3) and motion.shape == (n, len(STEPS), 4)
               and hits.dtype.kind == motion.dtype.kind == sensitive.dtype.kind == 'i',
               'evidence shape')
        seen, unseen, pair = hits.T
        active, right, union, wrong = motion.transpose(2, 0, 1)
        _check((sensitive > 0).all() and (sensitive <= CELLS).all() and (hits >= 0).all()
               and (hits <= sensitive[:, None]).all() and (pair <= np.minimum(seen, unseen)).all()
               and (seen+unseen-pair <= sensitive).all() and (motion >= 0).all()
               and (motion <= 2*CELLS).all() and (union > 0).all()
               and (right <= active).all() and (active <= union).all(), 'counts')
        if name == 'one':
            exposure = sensitive, active
        else:
            _check(np.array_equal(sensitive, exposure[0]) and np.array_equal(active, exposure[1]),
                   'common truth')
        iou = right/union
        scores[name] = dict(pair=pair/sensitive, unseen=unseen/sensitive, late=iou[:, -1])
        curves[name] = dict(recovered=recovered, exact_paths=sum(d['exact_paths'] for d in data),
                            bytes_mean=float(np.mean([d['model_bytes'] for d in data])),
                            sensitive_hits=(hits/sensitive[:, None]).mean(0).tolist(),
                            motion=iou.mean(0).tolist(), errors_per_board=(wrong.mean(0)/2).tolist())
    def compare(a, b, metric):
        return next_hidden._paired(scores[a][metric]-scores[b][metric])
    paired = dict(second_command=compare('two', 'one', 'unseen'),
                  pair=compare('eight', 'other', 'pair'),
                  late=compare('eight', 'other', 'late'),
                  learning=compare('eight', 'one', 'late'))
    sensitivity = float(exposure[0].mean()/CELLS)
    activity = (exposure[1].mean(0)/(2*CELLS)).tolist()
    decision = dict(exposure=min(sensitivity, *activity) >= .05,
                    second_command=paired['second_command']['supported'],
                    pair=curves['eight']['sensitive_hits'][2] >= .95 and paired['pair']['supported'],
                    rollout=curves['eight']['motion'][-1] >= .90 and paired['late']['supported']
                    and paired['learning']['supported'])
    decision['passed'] = all(decision.values())
    return dict(curves=curves, paired=paired, sensitivity=sensitivity,
                activity=activity, decision=decision)


def run(seed, pilot=False):
    worlds = [_trial(seed, i) for i in range(3 if pilot else 24)]
    result = dict(seed=seed, pilot=pilot, steps=list(STEPS), worlds=worlds,
                  table_bytes=3**10+2*10, evidence_sha256=shared_run.digest(worlds))
    result.update(_stats(worlds))
    return result


def verify(result):
    worlds = result['worlds']
    _check(len(worlds) == (3 if result['pilot'] else 24) and result['steps'] == list(STEPS)
           and result['table_bytes'] == 59069 and result['evidence_sha256'] == shared_run.digest(worlds),
           'layout or digest')
    for i, w in enumerate(worlds):
        a, b, cmds = _world(result['seed'], i)
        board = jump._scenes([result['seed'], i], 98003, 1)[0]
        _check((w['stride'], w['other'], w['first']) == (list(a), list(b), int(cmds[0, 0]))
               and w['test_sha256'] == jump._hash(board, cmds)
               and set(w['results']) == set(METHODS), 'world')
        for d in w['results'].values():
            cols = d['selected']
            _check(len(cols) == len(set(cols)) == 10 and min(cols) >= 0 and max(cols) <= jump.CMD
                   and all(type(c) is int for c in cols) and d['exact_paths'] in (0, 1, 2)
                   and d['model_bytes'] > 0 and all(re.fullmatch('[a-f0-9]{64}', h) for h in
                   (w['training_sha256'], w['truth_sha256'], d['forecast_sha256'],
                    d['model_sha256'], d['table_sha256'])), 'model or trace')
    for k, value in _stats(worlds).items():
        _check(result[k] == value, k)
    return True
