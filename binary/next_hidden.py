"""081. Infer a material from a single observation, then remember it on a fresh board."""
from hashlib import sha256
from math import isclose
import numpy as np

import lag_sand as world
import scale_sand as planner
import shared_sand as sand


# Training boards, matched evaluation boards, steps in each of three command blocks.
SIZES = dict(smoke=(16, 8, 3), pilot=(32, 12, 4), full=(128, 48, 6))
LAWS = ('normal', 'reversed', 'vertical')
SIDE = 64
CELLS = SIDE*SIDE
GOALS = planner.GOALS
CODES = (0, 7, 1, 6, 2, 5, 3, 4)
METHODS = ('memory', 'blind', 'swapped', 'known')


def _check(ok, why):
    if not ok:
        raise ValueError('Invalid hidden study '+why)


def _step(frame, command, material):
    """Reference simulator, used for training, the observation and post-choice scoring."""
    if material == 2:
        out = frame.copy()
        drop = (frame[:, :-1] == sand.GRAIN) & (frame[:, 1:] == sand.EMPTY)
        out[:, :-1][drop] = sand.EMPTY
        out[:, 1:][drop] = sand.GRAIN
        return out
    _check(material in (0, 1), 'material')
    right = command ^ material
    return np.where(right[:, None, None], sand.advance(frame, 1), sand.advance(frame, -1))


def _inputs(frame, command, material, offsets):
    """Read only the learned raster addresses. Insert the episode code at rank four."""
    flat = frame.reshape(len(frame), CELLS)
    x = np.empty((*flat.shape, 11), dtype=np.uint8)
    x[:, :, 3] = material
    for i, k in enumerate(offsets):
        j = i if i < 3 else i+1
        x[:, :, j] = (command[:, None] if k == world.N else
                      np.roll(flat, world.N//2-k, axis=1))
    return x.reshape(-1, 11)


def _fit(ex, seed, count):
    # Discover raster addresses on normal one-step transitions, as in 075.
    boards = sand.scenes(seed, 75001, count, SIDE)
    frames = np.repeat(boards, 2, axis=0)
    cmd = np.tile(np.array([0, 1], np.uint8), count)
    y = [_step(frames, cmd, k).ravel() for k in range(3)]
    sample = np.random.default_rng([seed, 75005]).choice(count*CELLS, 4096, replace=False)
    first = sample + (sample//CELLS)*CELLS
    rows = np.stack([first, first+CELLS], axis=1).ravel()
    candidates = world.candidates(frames, cmd)[rows]
    offsets = list(map(int, ex.select(candidates, y[0][rows], 10, seed)))
    _check(len(offsets) == len(set(offsets)) == 10 and min(offsets)>=0 and max(offsets)<=256,
           'discovery')
    x = np.concatenate([_inputs(frames, cmd, k, offsets) for k in range(3)])
    model = ex.fit('conditional', x, np.concatenate(y), world._groups(tuple(range(11))), 3)
    return model, offsets, boards


def _predict(model, frame, cmd, code, offsets):
    p = model.predict(_inputs(frame, cmd, code, offsets))
    _check(p.shape == (frame.size,) and p.dtype == np.uint8 and p.max() <= 2, 'predictions')
    return np.ascontiguousarray(p).reshape(frame.shape)


def infer(observed, hypotheses):
    """Minimum prediction error, independently per episode. Break ties by lower code."""
    errors = (observed[:, :, None] != hypotheses[:, None, :]).sum((-2, -1))
    memory = errors.argmin(axis=2).astype(np.uint8)
    memory.setflags(write=False)
    return memory, errors


def _forecast(model, start, plans, offsets):
    """Share hypothetical futures across all three hidden conditions and both goals."""
    n, k = len(start), len(CODES)
    seq = sha256()
    final = []
    for code in range(3):
        frame = np.repeat(start, k, axis=0)
        for actions in plans:
            frame = _predict(model, frame, np.tile(actions, n), code, offsets)
            seq.update(frame)
        final.append(frame.reshape(n, k, SIDE, SIDE))
    out = np.stack(final, axis=1)
    out.setflags(write=False)
    return out, seq.hexdigest()


def _reference(start, plans):
    seq = sha256()
    final = []
    for law in range(3):
        frame = np.repeat(start, len(CODES), axis=0)
        for actions in plans:
            frame = _step(frame, np.tile(actions, len(start)), law)
            seq.update(frame)
        final.append(frame.reshape(len(start), len(CODES), SIDE, SIDE))
    return np.stack(final, axis=1), seq.hexdigest()


def _grains(frames):
    # Starting board × material × target × plan
    counts = np.stack([(frames[..., y:v, x:u] == sand.GRAIN).sum((-2, -1))
                       for y, v, x, u in GOALS], axis=2)
    counts.setflags(write=False)
    return counts


def choose(counts, memory):
    """The planner sees predictions and the retained byte. Each ties-to-first rule is fixed."""
    by_code = counts.argmax(axis=-1)
    matched = by_code[np.arange(len(counts))[:, None], memory]
    pooled = counts.sum(axis=1, keepdims=True).argmax(axis=-1)
    return dict(memory=matched.tolist(), swapped=np.roll(matched, 1, axis=1).tolist(),
                blind=np.broadcast_to(pooled, matched.shape).tolist(), known=by_code.tolist())


def _terminal(paths, memory, actual):
    # Blind predictor gets the modal forecast over possible laws, ties to smaller byte.
    vary = actual.min(axis=1) != actual.max(axis=1)
    denom = vary.sum((1, 2, 3))
    _check((denom>0).all(), 'empty law comparison')
    inferred = paths[np.arange(len(paths))[:, None], memory]
    majority = np.stack([(paths == i).sum(axis=1) for i in range(3)]).argmax(0)
    options = dict(memory=inferred, swapped=np.roll(inferred, 1, axis=1),
                   blind=majority[:, None], known=paths)
    hits = {k: ((p == actual) & vary[:, None]).sum((2, 3, 4)).tolist() for k, p in options.items()}
    return dict(divergent=denom.tolist(), hits=hits)


def _paired(diff):
    gain, se = float(diff.mean()), float(diff.std(ddof=1)/np.sqrt(len(diff)))
    return dict(gain=gain, se=se, supported=gain>2*se, adverse=gain < -2*se)


def _stats(errors, choices, actual, terminal, scored):
    ids = errors.argmin(2)
    right = (ids == np.arange(3))
    confusion = [np.bincount(col, minlength=3).tolist() for col in ids.T]
    accuracy = float(right.mean())
    varying = np.asarray(terminal['divergent'])
    hits = {k: np.asarray(v).mean(1)/varying for k, v in terminal['hits'].items()}
    scores = dict(uniform=actual.mean(3), oracle=actual.max(3))
    for name in METHODS:
        picks = np.array(choices[name])
        scores[name] = np.take_along_axis(actual, picks[..., None], axis=-1)[..., 0]
    reward = {k: float(d.mean()) for k, d in scores.items()}
    gap = reward['oracle'] - reward['uniform']
    fraction = (reward['memory']-reward['uniform'])/gap if gap>0 else None
    counts = {k: _paired((scores['memory']-d).mean((1, 2))) for k, d in scores.items()
              if k != 'memory'}
    cells = {k: _paired(hits['memory']-d) for k, d in hits.items() if k != 'memory'}
    decision = None
    if scored:
        identification = accuracy >= .90
        prediction = (hits['memory'].mean() >= .80 and
                      all(cells[k]['supported'] for k in ('blind','swapped')))
        planning = (fraction is not None and fraction >= .60 and
                    all(counts[k]['supported'] for k in ('blind','swapped','uniform')))
        decision = dict(identification=identification, prediction=bool(prediction),
                        planning=planning, passed=bool(identification and prediction and planning))
    return dict(identification=accuracy, confusion=confusion,
                divergent_accuracy={k:float(v.mean()) for k,v in hits.items()}, grains=reward,
                grains_by_material={k:v.mean((0, 2)).tolist() for k,v in scores.items()},
                best_blind_after_scoring=float(actual.mean(1).max(-1).mean()),
                paired_grains=counts, paired_accuracy=cells, fraction_of_opportunity=fraction,
                decision=decision)


def run(stage, seed, ex):
    train, n, duration = SIZES[stage]
    model, offsets, boards = _fit(ex, seed, train)
    probe = sand.scenes(seed, 81001, n, SIDE)
    cmd = np.random.default_rng([seed, 81002]).integers(2, size=n, dtype=np.uint8)
    hypotheses = np.stack([_predict(model, probe, cmd, k, offsets) for k in range(3)], axis=1)
    observed = np.stack([_step(probe, cmd, k) for k in range(3)], axis=1)
    memory, errors = infer(observed, hypotheses)
    # A visible reset erases every spatial clue, preserving only the episode material.
    start = sand.scenes(seed, 81003, n, SIDE)
    _check(len(set(map(bytes, np.concatenate([boards, probe, start])))) == train+2*n,
           'overlapping boards')
    bits = (np.array(CODES)[None, :] >> np.arange(2, -1, -1)[:, None]) & 1
    plans = np.repeat(bits.astype(np.uint8), duration, axis=0)
    paths, forecast_hash = _forecast(model, start, plans, offsets)
    rewards = _grains(paths)
    choices = choose(rewards, memory)
    result = dict(train=train*6*CELLS, test=n*3*len(CODES)*len(plans)*CELLS,
                  train_boards=train, test_boards=n, steps=len(plans), side=SIDE,
                  codes=list(CODES), goals=[list(g) for g in GOALS], materials=list(LAWS),
                  offsets=offsets, train_sha256=world._digest(boards),
                  probe_sha256=world._digest(probe), observation_sha256=world._digest(observed),
                  probe_commands=cmd.tolist(), errors=errors.tolist(), memory=memory.tolist(),
                  start_sha256=world._digest(start), forecast_sha256=forecast_hash,
                  predicted=rewards.tolist(), choices=choices)
    truth, truth_hash = _reference(start, plans)
    actual = _grains(truth)
    terminal = _terminal(paths, memory, truth)
    return dict(**result, actual=actual.tolist(), terminal=terminal, truth_sha256=truth_hash,
                **_stats(errors, choices, actual, terminal, stage=='full'))


def verify(stage, seed, result, models, selection):
    """Reconstruct decisions from observation, terminal and target counts without simulation."""
    r = result
    train, n, duration = SIZES[stage]
    _check((r['train_boards'], r['test_boards'], r['steps'], r['side']) ==
           (train,n,3*duration,SIDE) and r['train']==train*6*CELLS
           and r['test']==n*3*len(CODES)*3*duration*CELLS and r['codes']==list(CODES)
           and r['goals']==[list(g) for g in GOALS] and r['materials']==list(LAWS), 'design')
    offsets = r['offsets']
    _check(len(offsets)==len(set(offsets))==10 and min(offsets)>=0 and max(offsets)<=256
           and selection==[dict(seed=seed, rows=8192, candidates=257, selected=offsets)],
           'offsets')
    _check(set(models)=={'conditional'}, 'model names')
    model = models['conditional']
    _check(model['train']==r['train'] and model['score_rows']==r['test']+n*3*CELLS
           and model['vote_entries']==model['score_rows']*3 and model['input_width']==11
           and model['target_bytes']==[0,1,2] and model['model']['tables']==11, 'model')
    cmd = np.random.default_rng([seed,81002]).integers(2, size=n, dtype=np.uint8)
    _check(cmd.tolist()==r['probe_commands'], 'probe commands')

    def counts(vals, shape, limit):
        arr = np.asarray(vals)
        _check(arr.shape==shape and arr.dtype.kind in 'iu' and arr.min()>=0
               and (arr<=limit).all(), 'counts')
        return arr

    errors = counts(r['errors'], (n,3,3), CELLS)
    predicted, actual = [counts(r[k], (n,3,2,len(CODES)), 288) for k in ('predicted','actual')]
    ids = counts(r['memory'], (n,3), 2)
    _check(np.array_equal(ids, errors.argmin(2)), 'retained byte')
    choices = r['choices']
    _check(set(choices)==set(METHODS), 'choice names')
    for i in range(n):
        for law in range(3):
            for goal in range(2):
                for name, code in [('known',law), ('memory',ids[i,law]),
                                   ('swapped',ids[i,law-1]), ('blind',None)]:
                    values = (predicted[i, :, goal].sum(0) if code is None
                              else predicted[i, code, goal])
                    chosen = max(range(len(CODES)), key=values.__getitem__)
                    _check(choices[name][i][law][goal] == chosen, 'plan')
    term = r['terminal']
    denom = counts(term['divergent'], (n,), len(CODES)*CELLS)
    _check((denom>0).all() and set(term['hits'])==set(METHODS), 'law differences')
    for k in METHODS:
        hits = counts(term['hits'][k], (n,3), denom[:, None])
        if k=='blind':
            _check((hits.sum(1) <= 2*denom).all(), 'blind forecast ceiling')
    _check(np.array_equal(actual[:, 2], np.repeat(actual[:, 2, :, :1], len(CODES), axis=2)),
           'vertical invariance')

    def match(got, want):
        if isinstance(want, dict):
            _check(got.keys()==want.keys(), 'statistic fields')
            for k,v in want.items():
                match(got[k], v)
        elif isinstance(want, float):
            _check(isclose(got,want,rel_tol=0,abs_tol=1e-12), 'statistic')
        else:
            _check(got==want, 'decision or count')
    for key, value in _stats(errors, choices, actual, term, stage=='full').items():
        match(r[key], value)
