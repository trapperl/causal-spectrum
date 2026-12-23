"""078. Choose a command sequence by counting grains in predicted destinations."""
from base64 import b64decode
from hashlib import sha256
from math import isclose

import numpy as np

import lag_sand as world
import shared_sand as sand

# One-step training boards, new planning boards, duration of each of four commands.
SIZES = dict(smoke=(32, 8, 3), pilot=(64, 16, 4), full=(256, 64, 6))
SIDE, BATCH = 64, 4
# All four-bit words, in a nested menu. Each adjacent pair is complementary.
CODES = (0, 15, 3, 12, 5, 10, 6, 9, 1, 14, 2, 13, 4, 11, 7, 8)
WIDTHS = (2, 4, 8, 16)
# Zero-based, half-open row and column slices.
GOALS = ((31, 55, 9, 21), (31, 55, 43, 55))
CONTROLS = ('uniform', 'toward', 'inverted')


def _check(ok, reason):
    if not ok:
        raise ValueError('Invalid sand '+reason)


def menu(duration):
    bits = ((np.asarray(CODES)[None, :] >> np.arange(3, -1, -1)[:, None]) & 1)
    return np.repeat(bits.astype(np.uint8), duration, axis=0)


def rewards(frames):
    """Board × plan × height × width to board × goal × plan. No motion model."""
    return np.stack([(frames[:, :, y:v, x:u] == sand.GRAIN).sum((-1, -2))
                     for y, v, x, u in GOALS], axis=1)


def _fit(seed, count, ex):
    x, y, boards = world.training(seed, count, SIDE)
    p = SIDE**2
    addresses = np.random.default_rng([seed, 75005]).choice(count*p, 4096, replace=False)
    left = addresses//p * (2*p) + addresses%p
    rows = np.stack((left, left+p), axis=1).ravel()
    offsets = tuple(map(int, ex.select(x[rows], y[rows], 10, seed)))
    _check(len(offsets) == len(set(offsets)) == 10 and min(offsets) >= 0
           and max(offsets) <= world.N, 'offsets')
    model = ex.fit('learned', x, y, world._groups(offsets), 3)
    return model, boards, offsets


def rollout(start, plans, predict):
    """Batch complete boards. Hash every path in board, plan, time, raster order."""
    digest = sha256()
    n, k = len(start), plans.shape[1]
    final = np.empty((n, k, SIDE, SIDE), np.uint8)
    for j in range(0, n, BATCH):
        batch = start[j:j+BATCH]
        actions = np.tile(plans, (1, len(batch)))
        frames = predict(np.repeat(batch, k, axis=0), actions)
        _check(frames.shape == (len(plans), len(batch)*k, SIDE, SIDE)
               and frames.dtype == np.uint8 and frames.max() <= 2, 'forecast')
        digest.update(frames.swapaxes(0, 1).tobytes())
        final[j:j+len(batch)] = frames[-1].reshape(-1, k, SIDE, SIDE)
    final.setflags(write=False)
    return final, digest.hexdigest()


def choose(predicted):
    """The first maximum wins. Swap paired commands for the wrong-wiring control."""
    decisions = {str(w): predicted[:, :, :w].argmax(2) for w in WIDTHS}
    inverted = np.arange(len(CODES)) ^ 1
    decisions['inverted'] = predicted[:, :, inverted].argmax(2)
    decisions['toward'] = np.tile(np.array([0, 1]), (len(predicted), 1))
    return {name: arr.tolist() for name, arr in decisions.items()}


def _alignment(actual, choices, seed):
    """Keep both goal choices together. Randomize only which board receives them."""
    rng = np.random.default_rng([seed, 78002])
    n = len(actual)
    ids = np.asarray(choices['16'])
    # payoff[i,j] sums both goal outcomes when board i uses board j's choices.
    payoff = actual[:, 0, ids[:, 0]] + actual[:, 1, ids[:, 1]]
    observed = int(np.trace(payoff))
    draws = 9999
    shuffled = rng.permuted(np.broadcast_to(np.arange(n), (draws, n)), axis=1)
    scores = payoff[np.arange(n), shuffled].sum(axis=1)
    ties_or_better = int((scores >= observed).sum())
    return dict(shuffled_expectation=float(payoff.mean()/2),
                gain=float(observed/(2*n)-payoff.mean()/2), draws=draws,
                ties_or_better=ties_or_better, p=(1+ties_or_better)/(1+draws))


def _readouts(predicted, choices, actual, scored, seed=0):
    # A board is the sole independent unit, with both goals weighted equally.
    best = actual.max(2)
    uniform = actual.mean(2)
    out = dict(uniform=float(uniform.mean()), oracle=float(best.mean()))
    chosen = {}
    for name, indices in choices.items():
        hit = np.take_along_axis(actual, np.asarray(indices)[:, :, None], axis=2)[:, :, 0]
        chosen[name] = hit
        out[name] = float(hit.mean())
    learned = chosen['16']
    paired = {}
    for name in (*CONTROLS, '2', '4', '8'):
        baseline = uniform if name == 'uniform' else chosen[name]
        d = (learned-baseline).mean(1)
        gain, se = float(d.mean()), float(d.std(ddof=1)/np.sqrt(len(d)))
        paired[name] = dict(gain=gain, se=se, supported=gain > 2*se, adverse=gain < -2*se)
    span = out['oracle'] - out['uniform']
    fraction = (out['16'] - out['uniform'])/span if span > 0 else None
    alignment = _alignment(actual, choices, seed)
    decision = None
    if scored:
        gains = {name: paired[name]['supported'] for name in CONTROLS}
        captures = fraction is not None and fraction >= .60
        aligned = alignment['gain'] > 0 and alignment['p'] <= .01
        decision = dict(gains=gains, captures=captures, uses_board=aligned,
                        passed=all(gains.values()) and captures and aligned)
    return dict(mean_grains=out, paired=paired, fraction_of_opportunity=fraction,
                oracle_hits=int((learned == best).sum()), regret=float((best-learned).mean()),
                prediction_mae=float(np.abs(predicted-actual).mean()),
                best_fixed_after_scoring=float(actual.mean(0).max(1).mean()),
                alignment=alignment, decision=decision)


def run(stage, seed, ex):
    train, n, duration = SIZES[stage]
    model, boards, offsets = _fit(seed, train, ex)
    start = sand.scenes(seed, 78001, n, SIDE)
    _check(len(set(map(bytes, start))) == n and
           not set(map(bytes, boards)).intersection(map(bytes, start)), 'board overlap')
    plans = menu(duration)
    future, forecast_hash = rollout(start, plans, lambda s, a: world.forecast(model, s, a))
    predicted = rewards(future)
    predicted.setflags(write=False)
    choices = choose(predicted)
    # Commit forecasts, every candidate utility and all selections before any test simulation.
    record = dict(train=train*2*SIDE**2, test=n*plans.size*SIDE**2,
                  train_boards=train, test_boards=n, steps=len(plans), side=SIDE,
                  codes=list(CODES), goals=[list(g) for g in GOALS], offsets=list(offsets),
                  train_sha256=world._digest(boards), start_sha256=world._digest(start),
                  forecast_sha256=forecast_hash, predicted=predicted.tolist(), choices=choices)
    truth, truth_hash = rollout(start, plans, world.reference)
    actual = rewards(truth)
    picks = choices['16'][0]
    sample = dict(board=0, initial=sand._pack(start[0]),
                  predicted=[sand._pack(future[0, i]) for i in picks],
                  actual=[sand._pack(truth[0, i]) for i in picks])
    return dict(**record, actual=actual.tolist(), truth_sha256=truth_hash, sample=sample,
                **_readouts(predicted, choices, actual, stage == 'full', seed))


def _unpack(data):
    packed = np.frombuffer(b64decode(data, validate=True), dtype=np.uint8)
    _check(packed.size == SIDE**2//4, 'sample size')
    a = ((packed[:, None] >> np.array([0, 2, 4, 6])) & 3).reshape(SIDE, SIDE)
    _check(a.max() <= 2, 'sample palette')
    return a


def verify(stage, seed, result, models, selection):
    """Audit choices, rewards and paired statistics from the public count matrices."""
    r = result
    train, n, duration = SIZES[stage]
    _check((r['train_boards'], r['test_boards'], r['steps'], r['side']) ==
           (train, n, duration*4, SIDE) and r['codes'] == list(CODES)
           and r['goals'] == [list(g) for g in GOALS], 'design')
    _check(r['train'] == train*2*SIDE**2 and r['test'] == n*16*duration*4*SIDE**2,
           'dimensions')
    pos = r['offsets']
    _check(len(set(pos)) == len(pos) == 10 and min(pos) >= 0 and max(pos) <= world.N
           and selection == [dict(seed=seed, rows=8192, candidates=257, selected=pos)],
           'position log')
    _check(set(models) == {'learned'}, 'models')
    m = models['learned']
    _check(m['train'] == r['train'] and m['score_rows'] == r['test']
           and m['vote_entries'] == r['test']*3 and m['input_columns'] == sorted(pos)
           and m['target_bytes'] == [0, 1, 2], 'fit')
    p, a = (np.asarray(r[key]) for key in ('predicted', 'actual'))
    for mat in (p, a):
        _check(mat.shape == (n, 2, 16) and mat.dtype.kind in 'iu'
               and mat.min() >= 0 and mat.max() <= 288, 'target counts')
    choices = r['choices']
    _check(set(choices) == {'2','4','8','16','toward','inverted'}, 'methods')
    for b in range(n):
        for g in range(2):
            score = p[b,g]
            for w in WIDTHS:
                _check(choices[str(w)][b][g] == max(range(w), key=score.__getitem__), 'argmax')
            _check(choices['toward'][b][g] == g and
                   choices['inverted'][b][g] == max(range(16), key=lambda i: score[i ^ 1]),
                   'controls')
    sample = r['sample']
    _check(sample['board'] == 0, 'example index')
    _unpack(sample['initial'])
    for key, mat in [('predicted', p), ('actual', a)]:
        _check(len(sample[key]) == 2, 'sample count')
        for g, (y, v, x, u) in enumerate(GOALS):
            count = (_unpack(sample[key][g])[y:v, x:u] == sand.GRAIN).sum()
            _check(count == mat[0, g, choices['16'][0][g]], 'sample reward')

    def match(got, want):
        if isinstance(want, dict):
            _check(got.keys() == want.keys(), 'statistics')
            for k, value in want.items():
                match(got[k], value)
        elif isinstance(want, float):
            _check(isclose(got, want, rel_tol=0, abs_tol=1e-12), 'statistic')
        else:
            _check(got == want, 'decision or count')
    for k, value in _readouts(p, choices, a, stage == 'full', seed).items():
        match(r[k], value)
