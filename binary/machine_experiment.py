"""009. Learn four button responses, restart, then handle a possible local change.

One unit is one button/lamp pair. The learner sees the four toggles of its
chosen action. The simulator alone supplies those toggles and scores recovery.
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations
import math
from operator import index
from time import perf_counter

import numpy as np

from machine_goals import score_goals
from night_experiment import _merge, fingerprint


PRE, POST = 48, 16
STEPS = PRE+POST
GROUPS = ('stable', 'drift')
METHODS = ('local', 'global', 'frozen', 'random')
HEADLINES = ('pre_exact', 'post_exact', 'post_probes', 'post_wrong', 'goal_correct')
COLUMNS = [f'{g}/{m}/{k}' for g in GROUPS for m in METHODS for k in HEADLINES]
PRESS = ('action', 'known', 'pred', 'actual', 'conflict', 'solved')
AUDIT = ('audit_known', 'audit_pred')
COMPARISONS = len(METHODS)*len(GROUPS)*(len(PRESS)*STEPS + 2*len(AUDIT)*64)
POPCOUNT = np.array([x.bit_count() for x in range(16)], np.int64)
WEIGHTS = 1 << np.arange(4, dtype=np.int64)


def _codes():
    """Enumerate all binary functions on each unordered pair, removing duplicates."""
    codes = set()
    for i, j in combinations(range(4), 2):
        for rule in range(16):
            code = 0
            for x in range(16):
                address = ((x >> i) & 1) + 2*((x >> j) & 1)
                code |= ((rule >> address) & 1) << x
            codes.add(code)
    return np.array(sorted(codes), np.int64)


TRUTH_CODES = _codes()
BANK = (TRUTH_CODES[:, None] >> np.arange(16)) & 1


def draw(base, n):
    """Use independent streams for machine identities, changed units and random probes."""
    base, n = index(base), index(n)
    if n <= 0:
        raise ValueError('Require a positive number of machines')
    def rng(part):
        return np.random.default_rng([89500, base, part])
    before = rng(0).integers(len(BANK), size=(n, 4, 4))
    changed = rng(1).integers(16, size=n)
    after = before.copy()
    key = np.arange(n), changed//4, changed%4
    # Complement reverses the order of a complement-closed bank.
    after[key] = len(BANK)-1-before[key]
    random_actions = rng(2).integers(64, size=(n, STEPS))
    return before, after, random_actions


def responses(ids):
    """Evaluator's full action table, each entry packed with lamp 1 in bit 0."""
    return (BANK[ids]*WEIGHTS[:, None]).sum(axis=2).reshape(len(ids), 64)


def _integer(a, shape, limit):
    a = np.asarray(a)
    if (a.dtype.kind not in 'iu' or a.shape != shape or
            a.min() < 0 or a.max() >= limit):
        raise ValueError(f'Expected integers of shape {shape} in [0,{limit})')
    return np.asarray(a, np.int64)


def _restart(pool, lights):
    """Serialize only current beliefs and observable lamps at the fixed boundary.

    The step and policy are fixed by the protocol. Random probes are indexed by
    absolute step on the same exogenous tape, so no random state needs restoring.
    """
    n = len(pool)
    blob = lights.astype(np.uint8).tobytes() + np.packbits(pool).tobytes()
    raw = np.frombuffer(blob, np.uint8)
    restored = np.unpackbits(raw[n:]).reshape(pool.shape).astype(bool)
    lamps = raw[:n].astype(np.int64)
    if not np.array_equal(pool, restored) or not np.array_equal(lights, lamps):
        raise AssertionError('Restart lost machine state')
    return restored, lamps


def _decide(votes, count, step, random_action, where):
    """No machine identities, change indicator or future readings enter a decision."""
    n = len(votes)
    if random_action is None:
        separation = (votes*(count-votes)).sum(2).reshape(n, 64)
        action = separation.argmax(1)
    else:
        action = random_action
    complete = (count == 1).reshape(n, 16).all(1)
    patrol = 16*(step % 4) + (step//4) % 16
    return where(complete, patrol, action)


def _masks(votes, count, weights):
    pred = votes == count
    known = pred | (votes == 0)
    return (known*weights[:, None]).sum(2).reshape(len(votes), 64), \
           (pred*weights[:, None]).sum(2).reshape(len(votes), 64)


def _update(pool, rows, button, matches, method, where):
    old = pool[rows, button]
    narrowed = old & matches
    empty = ~narrowed.any(-1)
    if method == 'global':
        reset = empty.any(-1)
        pool |= reset[:, None, None, None]
        pool[rows, button] = where(reset[:, None, None], matches, narrowed)
    else:
        fallback = old if method == 'frozen' else matches
        pool[rows, button] = where(empty[:, :, None], fallback, narrowed)
    return empty


def simulate(before, after, random_actions=None, method='local', torch=None,
             guard=lambda: None, restart=True):
    """One matched arm on NumPy or CUDA. Return six press fields and two full audits.

    Both backends use exact binary dot products, each sum at most 70. All
    disagreement scores, state updates, ties and reported values are integral.
    The first global maximum wins ties in both NumPy and PyTorch.
    """
    if method not in METHODS or len(before) == 0:
        raise ValueError('Unknown method or empty batch')
    if torch is not None and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    n = len(before)
    def device(a):
        return a if torch is None else torch.from_numpy(a).to('cuda')
    def host(a):
        return a if torch is None else a.cpu().numpy()
    def vote(p):
        if torch is None:
            return (p.astype(np.float32) @ matrix).astype(np.int64)
        return torch.mm(p.reshape(-1, len(BANK)).float(), matrix).to(
            torch.int64).reshape(n, 4, 4, 16)

    guard()
    where = np.where if torch is None else torch.where
    pre, post = (device(_integer(ids, (n, 4, 4), len(BANK))) for ids in (before, after))
    tape = device(_integer(random_actions, (n, STEPS), 64)) if method == 'random' else None
    bank, matrix = device(BANK), device(BANK.astype(np.float32))
    rows, units, weights = map(device, (np.arange(n), np.arange(4), WEIGHTS))
    pool = device(np.ones((n, 4, 4, len(BANK)), bool))
    lights = device(np.zeros(n, np.int64))
    out = {k: device(np.zeros((n, STEPS), np.int64)) for k in PRESS}
    out.update({k: device(np.zeros((n, 2, 64), np.int64)) for k in AUDIT})
    for step in range(STEPS):
        guard()
        if step == PRE and restart:
            pool, lights = map(device, _restart(host(pool), host(lights)))
        votes = vote(pool)
        count = pool.sum(-1)[..., None]
        action = _decide(votes, count, step,
                         None if tape is None else tape[:, step], where)
        known, pred = _masks(votes, count, weights)
        out['action'][:, step] = action
        out['known'][:, step] = known[rows, action]
        out['pred'][:, step] = pred[rows, action]

        # Execute the chosen action, observing only the lamp transition.
        world = pre if step < PRE else post
        b, x = action//16, action % 16
        change = (bank[world[rows, b], x[:, None]]*weights).sum(1)
        new_lights = lights ^ change
        observed = lights ^ new_lights
        lights = new_lights
        out['actual'][:, step] = observed
        bits = (observed[:, None] & weights) != 0
        matches = bank.T[x, None, :] == bits[:, :, None]
        conflict = _update(pool, rows, b, matches, method, where)
        out['conflict'][:, step] = (conflict*weights).sum(1)

        # Membership in the true state is an audit, never a stopping signal.
        retained = pool[rows[:, None, None], units[None, :, None], units[None, None, :], world]
        solved = (pool.sum(-1) == 1) & retained
        out['solved'][:, step] = solved.reshape(n, 16).all(1)
        if step+1 in (PRE, STEPS):
            audit = _masks(vote(pool), pool.sum(-1)[..., None], weights)
            for k, a in zip(AUDIT, audit):
                out[k][:, int(step >= PRE)] = a
    return {k: host(a) for k, a in out.items()}


def _first(event):
    """Number of presses through first success, capped at the window length."""
    return np.where(event.any(axis=1), event.argmax(axis=1)+1, event.shape[1])


def evaluate(history, true_pre, true_post, seed):
    """Keep prequential, full-table, never-pressed and held-out goal scores separate."""
    n = len(true_pre)
    changed = (true_pre != true_post).any(axis=1)
    h = history
    wrong = h['known'] & (h['pred'] ^ h['actual'])
    if not np.array_equal(wrong, h['conflict']):
        raise AssertionError('Contradictions differ from wrong known toggles')
    if wrong[:, :PRE].any() or wrong[~changed].any():
        raise AssertionError('A stationary noiseless unit was contradicted')
    detected = wrong[:, PRE:] != 0
    totals = dict(n=n, detected=int(detected.any(axis=1).sum()),
                  detection_steps=int(_first(detected).sum()))
    seen = np.zeros((n, 64), bool)
    for j, (stage, sl, truth) in enumerate((('pre', slice(0, PRE), true_pre),
                                           ('post', slice(PRE, STEPS), true_post))):
        seen[np.arange(n)[:, None], h['action'][:, sl]] = True
        known, pred = (h[k][:, j] for k in AUDIT)
        errors = known & (pred ^ truth)
        exact = ((known == 15) & (errors == 0)).all(axis=1)
        if not np.array_equal(exact, h['solved'][:, sl.stop-1]):
            raise AssertionError('Full audit disagrees with singleton recovery')
        effort = _first(h['solved'][:, sl])
        if j:
            effort[(~changed) & (h['solved'][:, PRE-1] == 1)] = 0
        metrics = dict(known=POPCOUNT[h['known'][:, sl]].sum(),
                       wrong=POPCOUNT[wrong[:, sl]].sum(), exact=exact.sum(),
                       probes=effort.sum(), audit_known=POPCOUNT[known].sum(),
                       audit_wrong=POPCOUNT[errors].sum(),
                       audit_correct=(POPCOUNT[known]-POPCOUNT[errors]).sum(),
                       unseen_bits=4*(~seen).sum(), unseen_known=POPCOUNT[known[~seen]].sum(),
                       unseen_wrong=POPCOUNT[errors[~seen]].sum())
        totals.update({stage+'_'+k: int(v) for k, v in metrics.items()})
    totals.update(score_goals(true_post, h['audit_known'][:, 1], h['audit_pred'][:, 1], seed))
    return totals


def _signature(arrays):
    return fingerprint({k: [list(a.shape), sha256(np.asarray(a, '<i8').tobytes()).hexdigest()]
                        for k, a in arrays.items()})


def block(base, n, torch=None, verify=False, guard=lambda: None):
    base, n = index(base), index(n)
    initial, shifted, random_actions = draw(base, n)
    truth = responses(initial)
    signatures = dict(panel=_signature(dict(initial=initial, shifted=shifted, tape=random_actions)))
    times, totals, prefixes = {}, {}, {}
    count = 0
    for group, final in zip(GROUPS, (initial, shifted)):
        start = perf_counter()
        target = responses(final)
        totals[group] = {}
        for method in METHODS:
            guard()
            h = simulate(initial, final, random_actions, method, torch, guard)
            if verify and torch is not None:
                reference = simulate(initial, final, random_actions, method, guard=guard)
                for k in reference:
                    np.testing.assert_array_equal(h[k], reference[k], strict=True, err_msg=k)
            count += sum(a.size for a in h.values())
            signatures[group+'/'+method] = _signature(h)
            prefix = _signature({k: h[k][:, :PRE] for k in PRESS})
            if prefixes.setdefault(method, prefix) != prefix:
                raise AssertionError('Matched histories diverged before change')
            totals[group][method] = evaluate(h, truth, target, base+50)
        if len({t['goal_n'] for t in totals[group].values()}) != 1:
            raise AssertionError('Unmatched goal opportunities')
        times[group] = perf_counter()-start
    scores = [totals[g][m][k] for g in GROUPS for m in METHODS for k in HEADLINES]
    return dict(base=base, per_condition=n, comparisons=count,
                signatures=signatures, totals=totals, scores=scores), times


def blank():
    return dict(completed=0, signatures=[], totals={}, scores=[], paired={})


# Paired gains use the same number of drawn machines in each block, including
# machines without an eligible goal. Conditional goal rates are reported below.
SCALES = dict(pre_exact=1, post_exact=1, pre_probes=-1, post_probes=-1,
              pre_audit_correct=256, post_audit_correct=256, pre_known=4*PRE,
              post_known=4*POST, pre_wrong=-4*PRE, post_wrong=-4*POST,
              detected=1, detection_steps=-1, goal_correct=1, goal_wrong=-1, goal_answered=1)


def accumulate(progress, record):
    progress['completed'] += 1
    progress['signatures'].append(fingerprint(record))
    progress['scores'].append(record['scores'])
    _merge(progress['totals'], record['totals'])
    for group, methods in record['totals'].items():
        for m in METHODS[1:]:
            a, b = methods['local'], methods[m]
            if a['n'] != b['n'] or a['n'] != record['per_condition']:
                raise ValueError('Unmatched machines')
            pair = progress['paired'].setdefault(f'{group}/local-{m}', {})
            for k, scale in SCALES.items():
                gain = (a[k]-b[k]) * (1 if scale > 0 else -1)
                pair.setdefault(k, Counter()).update(blocks=1, n=abs(scale)*a['n'],
                    gain=gain, squares=gain**2, wins=int(gain > 0), ties=int(gain == 0))


def paired(row):
    b, n = row['blocks'], row['n']
    se = math.sqrt((b*row['squares']-row['gain']**2)/(b-1))/n if b > 1 else None
    return dict(gain=round(row['gain']/n, 8), se=None if se is None else round(se, 8),
                wins=row['wins'], ties=row['ties'], blocks=b)


def rates(t):
    def ratio(a, b):
        return round(a/b, 8) if b else None
    n = t['n']
    r = dict(detected=ratio(t['detected'], n), detection_steps=ratio(t['detection_steps'], n),
             goal_coverage=ratio(t['goal_answered'], t['goal_n']),
             goal_accuracy=ratio(t['goal_correct'], t['goal_answered']),
             goal_success=ratio(t['goal_correct'], t['goal_n']))
    for stage, length in (('pre_', PRE), ('post_', POST)):
        for k in ('exact', 'probes'):
            r[stage+k] = ratio(t[stage+k], n)
        for kind, bits in (('', 4*length*n), ('audit_', 256*n),
                           ('unseen_', t[stage+'unseen_bits'])):
            key = stage+kind
            known = t[key+'known']
            r[key+'coverage'] = ratio(known, bits)
            r[key+'accuracy'] = ratio(known-t[key+'wrong'], known)
    return r


def summarize(progress):
    return dict(completed=progress['completed'], digest=fingerprint(progress['signatures']),
                score_columns=COLUMNS, block_digests=progress['signatures'],
                block_scores=progress['scores'], functions=len(BANK),
                pre_presses=PRE, post_presses=POST, totals=progress['totals'],
                rates={g: {m: rates(v) for m, v in methods.items()}
                       for g, methods in progress['totals'].items()},
                paired={g: {k: paired(v) for k, v in row.items()}
                        for g, row in progress['paired'].items()})
