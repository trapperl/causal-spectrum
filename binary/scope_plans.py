"""104. Choose plans for competing goals on ordinary and denser unseen boards."""
from base64 import b64decode, b64encode
import zlib

import numpy as np

import extend_inputs as grid
import next_hidden
import reach_branch as branch
import reach_control as control
from scope_core import fit
import shared_run


DOMAINS = ('ordinary', 'dense')
MODELS = ('first', 'free')
CONTROLS = ('greedy', 'random', 'constant')
P, G = control.PLANS, control.GOALS


def _check(ok):
    if not ok:
        raise ValueError('Invalid planning record')


def _transfer(s):
    # Independent initial scenes, same hidden stride and same paired objectives.
    rng = np.random.default_rng([s, 104001])
    slots = rng.choice(64, 2*G, replace=False).reshape(2, G)
    rate = int(rng.integers(42, 55))
    u = rng.integers(100, size=(1, 64, 64))
    dense = (u < rate).astype('u1') + 2*(u >= 84).astype('u1')
    normal = grid._scenes(s, 104002, 1)
    return (normal, dense), slots


def _score(frame, slots):
    counts = (frame == 1).reshape(len(frame), 8, 8, 8, 8).sum((2, 4)).reshape(-1, 64)
    return (counts[:, slots[0]] - counts[:, slots[1]]).astype('i2')


def _lock(rule, board, slots):
    """Search all six two-step decisions, sharing common prefixes, without feedback."""
    state = board
    greedy = np.zeros(G, dtype=int)
    for _ in range(control.DEPTH):
        state = np.repeat(state, 2, axis=0)
        cmd = np.arange(len(state), dtype='u1') % 2
        for _ in range(control.HOLD):
            state = branch.step(rule, state, cmd)
        predicted = _score(state, slots)
        left = 2*greedy
        goals = np.arange(G)
        greedy = left + (predicted[left+1, goals] > predicted[left, goals])
    chosen = predicted.argmax(0)
    for arr in (state, predicted, chosen, greedy):
        arr.setflags(write=False)
    return state, predicted, chosen, greedy


def _pack(actual, predicted):
    # Signed counts lie in [-64,64]. Store the truth and bytewise XOR residuals.
    a = (actual+64).astype('u1')
    data = np.stack([a] + [a ^ (b+64).astype('u1') for b in predicted])
    return b64encode(zlib.compress(data.tobytes(), level=9)).decode('ascii')


def _unpack(string):
    z = zlib.decompressobj()
    raw = z.decompress(b64decode(string, validate=True), 3*P*G+1)
    _check(z.eof and not z.unused_data and len(raw) == 3*P*G)
    data = np.frombuffer(raw, dtype='u1').reshape(3, P, G).astype('i2')
    data[1:] ^= data[0]
    _check(data.max() <= 128)
    return data - 64


def _scored(board, slots, stride, locked):
    # All 64 reference rollouts are scored independently of the shared prefix tree.
    true = np.repeat(board, P, axis=0)
    for cmd in control._plans().T:
        true = grid._reference(true, cmd, stride)
    scores = _score(true, slots)
    exact = [int((a == true).all((1, 2)).sum()) for a, *_ in locked]
    return dict(scores=_pack(scores, [b for _, b, *_ in locked]), exact=exact,
                choices=[c.tolist() for _, _, c, _ in locked] + [locked[0][3].tolist()],
                end_sha256=grid._hash(true, *(a for a, *_ in locked)))


def _case(s):
    stride = branch.stride_for(s)
    x, y = control._observe(s, stride)
    learned = [fit(x, y, s, first=k == 'first') for k in MODELS]
    boards, slots = _transfer(s)
    # Lock both methods on both distributions before the first transfer outcome.
    locked = [[_lock(rule, board, slots) for rule in learned] for board in boards]
    return dict(stride=list(stride), slots=slots.tolist(), input_sha256=grid._hash(x, y, *boards),
                graphs=[dict(root=int(r), nodes=a.tolist()) for r, a in learned],
                **{k:_scored(b, slots, stride, preds)
                   for k, b, preds in zip(DOMAINS, boards, locked, strict=True)})


def _summary(records):
    n = len(records)
    exact = np.array([r['exact'] for r in records])
    choices = np.array([r['choices'] for r in records])
    _check(exact.shape == (n, 2) and exact.dtype.kind == 'i' and 0 <= exact.min() <= exact.max() <= P
           and choices.shape == (n, 3, G) and choices.dtype.kind == 'i'
           and 0 <= choices.min() <= choices.max() < P)
    data = np.stack([_unpack(r['scores']) for r in records])
    true = data[:, 0]
    _check(np.array_equal(data[:, 1:].argmax(2), choices[:, :2]))
    # A board with even one wrong predicted goal score cannot be an exact endpoint.
    _check((exact <= (data[:, 1:] == true[:, None]).all(3).sum(2)).all())
    scores = {k:true[np.arange(n)[:, None], choices[:, i], np.arange(G)]
              for i, k in enumerate((*MODELS, 'greedy'))}
    scores.update(random=true.mean(1), constant=true[:, [0, -1]].max(1))
    best = true.max(1)
    informative = best > true.min(1)
    unique = (true == best[:, None]).sum(1) == 1
    comparisons = {k:next_hidden._paired((scores['first'] - scores[k]).mean(1))
                   for k in ('free', *CONTROLS)}
    return dict(goals=n*G, informative=int(informative.sum()), unique=int(unique.sum()),
                best=float(best.mean()), means={k:float(a.mean()) for k, a in scores.items()},
                regret={k:float((best - a).mean()) for k, a in scores.items()},
                optimal={k:int(((a == best) & informative).sum()) for k, a in scores.items()
                         if k != 'random'},
                unique_optimal={k:int(((a == best) & unique).sum()) for k, a in scores.items()
                                if k != 'random'},
                paired=comparisons, endpoints=n*P,
                exact={k:int(x.sum()) for k, x in zip(MODELS, exact.T, strict=True)},
                exact_gain=next_hidden._paired((exact[:, 0] - exact[:, 1])/P))


def _stats(worlds):
    reports = {k:_summary([w[k] for w in worlds]) for k in DOMAINS}
    decision = {}
    for k, r in reports.items():
        decision[k+'_exposure'] = r['informative'] >= .90*r['goals']
        decision[k+'_planning'] = (r['optimal']['first'] >= .90*r['informative']
                                   and r['regret']['first'] <= .25
                                   and all(r['paired'][m]['supported'] for m in CONTROLS))
        pair = r['paired']['free']
        decision[k+'_retained'] = pair['gain'] - 2*pair['se'] > -.25
    decision['dense_endpoints'] = reports['dense']['exact_gain']['supported']
    decision['passed'] = all(decision.values())
    return dict(reports=reports, decision=decision)


def run(seed, pilot=False):
    worlds = [_case(seed+i) for i in range(3 if pilot else 24)]
    return dict(seed=seed, pilot=pilot, worlds=worlds, evidence_sha256=shared_run.digest(worlds),
                **_stats(worlds))


def verify(r):
    worlds = r['worlds']
    _check(len(worlds) == (3 if r['pilot'] else 24) and shared_run.digest(worlds) == r['evidence_sha256'])
    for i, w in enumerate(worlds):
        s = r['seed']+i
        boards, slots = _transfer(s)
        stride = branch.stride_for(s)
        _check(list(stride) == w['stride'] and slots.tolist() == w['slots']
               and len(w['graphs']) == 2 and grid._hash(*control._observe(s, stride), *boards)
               == w['input_sha256'])
        for e in w['graphs']:
            _check(0 <= e['root'] < 3+len(e['nodes']))
            for j, (a, left, middle, right) in enumerate(e['nodes']):
                _check(0 <= a <= grid.CMD and all(0 <= b < 3+j for b in (left, middle, right)))
        for k in DOMAINS:
            h = w[k]['end_sha256']
            _check(len(h) == 64 and bytes.fromhex(h).hex() == h)
    for k, v in _stats(worlds).items():
        _check(r[k] == v)
