"""159. Compare frozen maps by real pair outcomes, with original-level pairing.

Call load(library), checks(), then score() separately on each fold. Only
aggregate() decides the comparison. The replay is never part of its input.

pair_totals and joint_total are sums of window losses in billionths. Divide
them by windows * unit. Divide total, gains, penalties, lower bounds and all
damage or question contrasts by den * unit (den = 6 * windows). This keeps
every decision exact, including across folds of different sizes. Gains are
rival minus Protect. Positive means Protect has lower loss. Per-question
costs have the opposite sign, so positive means Protect did worse.
"""
import ctypes as ct
from itertools import chain
from pathlib import Path

from distill158_score import PAIRS, UNIT, _loss, _marginals, _pair, _require, _worst


PRIMARY = ('mean', 'ward')
DIRECT = ('direct_mean', 'direct_ward')
RIVALS = PRIMARY + ('direct_protect',) + DIRECT + ('greedy', 'shuffle')
MAPS = ('protect',) + RIVALS
ARMS = MAPS + ('U', 'prior')
REPS = 42000
RANKS = dict(primary=41650, broader=41900)
_library = None


def load(path):
    global _library
    lib = ct.CDLL(str(Path(path).resolve()))
    fn = lib.distill159_boot
    vec, u = ct.POINTER(ct.c_int64), ct.c_uint64
    fn.argtypes = (vec, u, u, u, vec, u)
    fn.restype = ct.c_int
    _library = lib
    return lib


def _draws(rows, fold):
    _require(_library is not None, 'call load(path) before scoring')
    n, width = len(rows), len(ARMS)
    _require(0 < n <= 13730 and all(len(row) == width for row in rows),
             'invalid bootstrap shape')
    _require(all(type(v) is int and 0 <= v <= 24 * UNIT for row in rows for v in row),
             'source loss out of bounds')
    flat = (ct.c_int64 * (n * width))(*chain.from_iterable(rows))
    output = (ct.c_int64 * (REPS * width))()
    status = _library.distill159_boot(flat, n, width, fold, output, REPS)
    _require(status == 0, 'invalid bootstrap input')
    return {k: output[j::width] for j, k in enumerate(ARMS)}


def _penalties(draws, reference, gain, primary):
    # Center the paired contrast, not the separate arm totals or their ranks.
    errors = sorted(a - b - gain for a, b in zip(draws, reference, strict=True))
    _require(len(errors) == REPS, 'wrong number of bootstrap replicates')
    return {key + '_penalty': max(0, errors[rank - 1]) for key, rank in RANKS.items()
            if primary or key == 'broader'}


def _arm(pred, actual, rows, index):
    totals, joint = [0] * 6, 0
    modes = [bytearray() for _ in PAIRS]
    joint_modes = bytearray()
    cache = {}
    for i, (p, y) in enumerate(zip(pred, actual, strict=True)):
        p = tuple(p)
        _require(len(p) == 16 and all(type(v) is int and 0 <= v < 2**32 for v in p)
                 and sum(p) > 0, 'invalid joint counts')
        if p not in cache:
            pairs, _ = _marginals(p)
            # list.index returns the lowest code if modes tie.
            cache[p] = (pairs, [q.index(max(q)) for q in pairs], p.index(max(p)))
        pairs, answers, joint_answer = cache[p]
        joint += _loss(p, y)
        joint_modes.append(joint_answer)
        for j, (a, b) in enumerate(PAIRS):
            loss = _loss(pairs[j], _pair(y, a, b))
            rows[i // 2][index] += loss
            totals[j] += loss
            modes[j].append(answers[j])
    arm = dict(pair_totals=totals, joint_total=joint, total=sum(totals))
    _require(sum(row[index] for row in rows) == arm['total'], 'lost window pairing')
    return arm, (modes, joint_modes)


def _changes(left, right):
    def mismatches(a, b):
        return sum(x != y for x, y in zip(a, b, strict=True))
    return dict(changed_by_question=[mismatches(a, b) for a, b in zip(left[0], right[0])],
                changed_joint=mismatches(left[1], right[1]))


def _summary(n, arms, budget_ok, fallback):
    den = 12 * n
    # Compute the maximum only after summing the question totals at this
    # level. A pooled worst question can differ from every fold's worst.
    for arm in arms.values():
        damage = [6 * (a - b) for a, b in zip(arm['pair_totals'], arms['U']['pair_totals'])]
        arm.update(damage_by_question=damage, damage=max(damage),
                   worst_questions=_worst(damage))
    ranking = sorted(MAPS, key=lambda k: (arms[k]['total'], k))
    return dict(originals=n, windows=2*n, unit=UNIT, den=den, margin=den*(UNIT // 1000),
                pairs=[list(p) for p in PAIRS], fallback_windows=fallback,
                arms=arms, ranking=ranking, budget_ok=budget_ok,
                unmatched=[k for k in MAPS if not budget_ok[k]],
                vs_controls={}, vs_direct={})


def _contrast(summary, candidate, rival, changes):
    a, b = summary['arms'][candidate], summary['arms'][rival]
    costs = [6 * (x - y) for x, y in zip(a['pair_totals'], b['pair_totals'])]
    gain = b['total'] - a['total']
    damage_gain = b['damage'] - a['damage']
    return dict(**changes, changed_answers=sum(changes['changed_by_question']),
                gain=gain, reversal=gain < 0,
                protect_minus_control_by_question=costs, worst_questions=_worst(costs),
                worst_absolute_gap_questions=_worst(list(map(abs, costs))),
                any_question_worse_by_over_margin=max(costs) > summary['margin'],
                damage_gain=damage_gain, lower_mean_but_higher_damage=gain > 0 > damage_gain)


def _comparisons():
    for k in ARMS[1:]:
        yield 'vs_controls', 'protect', k
    for k in DIRECT:
        yield 'vs_direct', 'direct_protect', k


def _families(k):
    return ('primary', 'broader') if k in PRIMARY else ('broader',)


def score(predictions, actual, *, fold, partition_changes, support, budget_ok):
    """Score one held-out fold. Two consecutive windows belong to one source.

    partition_changes counts supported pairs whose co-membership changed vs
    T-Protect. budget_ok records whether each of the eight maps has 16 roles.
    Fold 3 supplies the replay warning, never a decision about the winner.
    """
    w = len(actual)
    _require(type(fold) is int and 0 <= fold <= 3, 'invalid fold')
    _require(0 < w <= 2 * 13730 and w % 2 == 0, 'two windows per original required')
    _require(all(type(y) is int and 0 <= y < 16 for y in actual), 'invalid truth')
    _require(set(predictions) == set(ARMS) and all(len(v) == w for v in predictions.values()),
             'missing or misaligned predictions')
    _require(len(support) == w and all(type(x) is int and x >= 0 for x in support),
             'invalid support')
    _require(set(budget_ok) == set(MAPS) and all(type(x) is bool for x in budget_ok.values()),
             'invalid budget flags')
    _require(set(RIVALS) <= set(partition_changes) <= set(ARMS) and
             all(type(v) is int and 0 <= v <= 32640 for v in partition_changes.values()),
             'invalid partition comparison')
    for name, count in partition_changes.items():
        if count == 0:
            _require(all(tuple(a) == tuple(b) for a, b in
                         zip(predictions['protect'], predictions[name])),
                     'identical partitions must give identical counts')
    fallback = [i for i, count in enumerate(support) if not count]
    _require(all(tuple(predictions[k][i]) == tuple(predictions['prior'][i])
                 for i in fallback for k in ARMS), 'inconsistent fallback')

    n = w // 2
    rows = [[0] * len(ARMS) for _ in range(n)]
    arms, modes = {}, {}
    for j, name in enumerate(ARMS):
        arms[name], modes[name] = _arm(predictions[name], actual, rows, j)
    result = _summary(n, arms, dict(budget_ok), len(fallback))
    result.update(fold=fold, replay=fold == 3, bootstrap=dict(seed=15910 + fold,
                  rng='mt19937_64 rejection modulo n', replicates=REPS, ranks=dict(RANKS)))
    draws = _draws(rows, fold)
    for section, candidate, k in _comparisons():
        c = _contrast(result, candidate, k, _changes(modes[candidate], modes[k]))
        if candidate == 'protect':
            c['partition_changes'] = partition_changes.get(k)
            if k in RIVALS:
                c.update(_penalties(draws[k], draws[candidate], c['gain'], k in PRIMARY))
                for family in _families(k):
                    c[family + '_lower'] = c['gain'] - c[family + '_penalty']
        result[section][k] = c
    if fold == 3:
        result['likely_inconclusive_at_margin'] = any(
            result['vs_controls'][k]['primary_penalty'] >= result['margin'] for k in PRIMARY)
    return result


def _verdict(matched, changed, gain, margin, lower):
    if not matched:
        return 'unmatched_budget'
    if not changed:
        return 'no_test'
    if gain < margin:
        return 'fail'
    return 'pass' if lower > 0 else 'inconclusive'


def _family_status(controls, family, rivals):
    statuses = {controls[k][family + '_verdict'] for k in rivals}
    return next(v for v in ('unmatched_budget', 'no_test', 'fail', 'inconclusive', 'pass')
                if v in statuses)


def _sum_six(items, key):
    _require(all(len(item[key]) == 6 for item in items), 'expected six questions')
    return [sum(item[key][j] for item in items) for j in range(6)]


def aggregate(scores):
    """Pool rotations 0, 1 and 2 only. Never resample across fits.

    Each fold gain and penalty already carries its factor of 12*n_f*UNIT.
    Summing their integer numerators and using the pooled denominator gives
    precisely the original-weighted means, without three independent fits
    or any approximation to the weights.
    """
    scores = sorted(scores, key=lambda s: s['fold'])
    _require([s['fold'] for s in scores] == [0, 1, 2], 'need folds 0, 1 and 2 once each')
    for s in scores:
        _require(not s['replay'] and s['unit'] == UNIT and s['originals'] > 0
                 and s['den'] == 6 * s['windows'] == 12 * s['originals']
                 and s['bootstrap']['seed'] == 15910 + s['fold']
                 and s['bootstrap']['replicates'] == REPS and s['bootstrap']['ranks'] == RANKS,
                 'inconsistent rotation')
    arms = {}
    for name in ARMS:
        parts = [s['arms'][name] for s in scores]
        _require(all(sum(p['pair_totals']) == p['total'] for p in parts), 'invalid arm total')
        arms[name] = dict(pair_totals=_sum_six(parts, 'pair_totals'),
                          joint_total=sum(p['joint_total'] for p in parts),
                          total=sum(p['total'] for p in parts))
    budget = {k: all(s['budget_ok'][k] for s in scores) for k in MAPS}
    result = _summary(sum(s['originals'] for s in scores), arms, budget,
                      sum(s['fallback_windows'] for s in scores))
    result.update(folds=[0, 1, 2], fold_dens=[s['den'] for s in scores])
    for section, candidate, k in _comparisons():
        parts = [s[section][k] for s in scores]
        changes = dict(changed_by_question=_sum_six(parts, 'changed_by_question'),
                       changed_joint=sum(p['changed_joint'] for p in parts))
        c = _contrast(result, candidate, k, changes)
        result[section][k] = c
        gains = [p['gain'] for p in parts]
        _require(sum(gains) == c['gain'], 'gain mismatch across folds')
        c.update(fold_gains=gains, fold_signs=[(v > 0) - (v < 0) for v in gains],
                 opposing_signs=min(gains) < 0 < max(gains),
                 reversed_folds=[j for j, v in enumerate(gains) if v * c['gain'] < 0])
        if candidate != 'protect':
            continue
        counts = [p['partition_changes'] for p in parts]
        if None not in counts:
            c.update(partition_changes=sum(counts), fold_partition_changes=counts,
                     identical_folds=[j for j, v in enumerate(counts) if v == 0])
        if k not in RIVALS:
            continue
        c['budget_ok'] = budget[candidate] and budget[k]
        c['point_ok'] = c['gain'] >= result['margin']
        for family in _families(k):
            penalty, lower = family + '_penalty', family + '_lower'
            _require(all(p[penalty] >= 0 and p[lower] == p['gain'] - p[penalty]
                         for p in parts), 'invalid fold bound')
            c[penalty] = sum(p[penalty] for p in parts)
            c[lower] = sum(p[lower] for p in parts)
            c[family + '_verdict'] = _verdict(c['budget_ok'], c['partition_changes'],
                                               c['gain'], result['margin'], c[lower])
    controls = result['vs_controls']
    result['primary'] = _family_status(controls, 'primary', PRIMARY)
    result['broader'] = (_family_status(controls, 'broader', RIVALS)
                         if result['primary'] == 'pass' else 'primary_not_passed')
    result['lower_mean_but_higher_damage_against'] = [
        k for k in RIVALS if controls[k]['lower_mean_but_higher_damage']]
    return result


def checks():
    """Small artificial fixtures, including signed errors and paired draws."""
    _require(_loss((61, 1, 1, 1), 0) == 2929688, 'half-unit rounding')
    _require(_loss((1, 1, 1, 1), 2) == 3 * UNIT // 4, 'uniform Brier')
    _require(_verdict(True, 1, 9, 10, 1) == 'fail'
             and _verdict(True, 1, 10, 10, 1) == 'pass'
             and _verdict(True, 1, 10, 10, 0) == 'inconclusive', 'decision boundaries')
    # Error at one-based rank k is (k-1)-10-100. A negative quantile clips to 0.
    draws = range(REPS)
    _require(_penalties(draws, [10]*REPS, 100, True) ==
             dict(primary_penalty=41539, broader_penalty=41789)
             and _penalties(draws, [10]*REPS, REPS, True) ==
             dict(primary_penalty=0, broader_penalty=0), 'centered ranks')
    # Decimal digits encode the five source multiplicities. Independent
    # mt19937_64 recurrence gives these first three bootstrap totals per seed.
    anchors = [[21200, 14000, 2210], [1130, 1112, 22100],
               [21002, 20210, 21011], [11201, 12002, 11201]]
    for fold, expected in enumerate(anchors):
        d = _draws([[10**j + k for k in range(len(ARMS))] for j in range(5)], fold)
        _require(all(d[name][:3] == [x + 5*k for x in expected]
                     for k, name in enumerate(ARMS)), 'unpaired resamples or wrong seed')

    def fixture(fold, p, c, u, same=False):
        w = len(p)
        pred = {k: c for k in ARMS}
        pred.update(protect=p, U=u, prior=[uniform]*w, shuffle=p)
        changed = {k: int(not same and k != 'shuffle') for k in RIVALS}
        return score(pred, [0]*w, fold=fold, partition_changes=changed, support=[1]*w,
                     budget_ok={k: True for k in MAPS})

    right, wrong, uniform = (1,) + (0,)*15, (0,)*15 + (1,), (1,)*16
    # The controls make one error per source, in opposite windows. Resampling
    # windows instead of originals would give nonzero penalties.
    a = fixture(0, [right]*4, [right, wrong, wrong, right], [wrong]*4)
    scale = 24 * UNIT
    ca = a['vs_controls']['mean']
    _require(ca['gain'] == ca['primary_lower'] == ca['broader_lower'] == scale
             and ca['changed_by_question'] == [2]*6 and ca['changed_joint'] == 2
             and a['vs_controls']['prior']['changed_answers'] == 0
             and a['arms']['prior']['joint_total'] == 15*UNIT//4, 'paired Brier or ties')
    # One original gives gain +2, the other -2. Both upper errors equal +2.
    replay = fixture(3, [right]*2 + [wrong]*2, [wrong]*2 + [right]*2, [right]*4)
    cr = replay['vs_controls']['ward']
    _require(cr['gain'] == 0 and cr['primary_penalty'] == 2*scale
             and cr['broader_lower'] == -2*scale and replay['likely_inconclusive_at_margin'],
             'replay bound')

    # Each of two other folds hurts just one pair by 33/64. The hurt pair
    # differs across folds. One rotation has identical maps, still full weight.
    def cross(shift):
        return tuple(1 if (k >> shift) % 4 in (0, 3) else 7 for k in range(16))
    b = fixture(1, [cross(0)]*2, [uniform]*2, [uniform]*2)
    c = fixture(2, [cross(2)]*2, [cross(2)]*2, [uniform]*2, same=True)
    out = aggregate([a, b, c])
    cm, arm = out['vs_controls']['mean'], out['arms']['protect']
    _require(out['den'] == 48 and cm['gain'] == scale - 2*33*UNIT//64
             and cm['reversed_folds'] == [1] and cm['identical_folds'] == [2]
             and arm['damage'] == -48*UNIT + 12*33*UNIT//64
             and arm['worst_questions'] == [0, 5], 'pooled weighting or maximum')
    _require(out['primary'] == 'pass' and out['broader'] == 'no_test', 'family gate')
    a['budget_ok']['ward'] = False
    unmatched = aggregate([a, b, c])
    _require(unmatched['primary'] == 'unmatched_budget'
             and unmatched['broader'] == 'primary_not_passed', 'unequal budget')
    try:
        aggregate([a, b, replay])
    except ValueError:
        return
    raise AssertionError('pooled a replay fold')
