"""Study 158. Paired real-outcome scoring with integer-only bootstrap.

Call load(shared_object), then checks(), then score(predictions, actual, ...).
Each consecutive pair of windows belongs to ONE retained source. Forecasts
must be frozen before the scorer receives truths. No individual rows leave it.

All losses are rounded at the window level, once, to units of 10^-9. Divide
pair_totals, joint_total and sign_totals by windows * unit for their means.
Divide total, damage, differences, radii and interval endpoints by den * unit.
The latter denominator is common even for per-question differences.
"""
import ctypes as ct
from itertools import chain, combinations
from pathlib import Path


UNIT = 10**9
REPS = 10000
PAIRS = tuple(combinations(range(4), 2))
PRIMARY = ('protect', 'mean', 'ward')
DIRECT = ('direct_protect', 'direct_ward')
ARMS = PRIMARY + ('U',) + DIRECT + ('fixed', 'shuffle', 'blend', 'prior', 'teacher')
WIDTH = 18 + len(ARMS)
_library = None


def load(path):
    global _library
    lib = ct.CDLL(str(Path(path).resolve()))
    fn = lib.distill158_boot
    vec = ct.POINTER(ct.c_int64)
    fn.argtypes = (vec, ct.c_uint64, ct.c_uint64, vec, ct.c_uint64)
    fn.restype = ct.c_int
    _library = lib
    return lib


def _require(ok, msg):
    if not ok:
        raise ValueError(msg)


def _pair(k, i, j):
    return ((k >> i) & 1) + 2 * ((k >> j) & 1)


def _marginals(counts):
    pairs = [[0] * 4 for _ in PAIRS]
    signs = [[0] * 2 for _ in range(4)]
    for k, x in enumerate(counts):
        for row, (i, j) in zip(pairs, PAIRS):
            row[_pair(k, i, j)] += x
        for i, row in enumerate(signs):
            row[(k >> i) & 1] += x
    return pairs, signs


def _loss(counts, outcome):
    # Sum over all bins (including both bins for one sign). Nonnegative,
    # so adding half the denominator before floor division breaks ties up.
    d = sum(counts)
    num = d * d - 2 * d * counts[outcome] + sum(x * x for x in counts)
    return (2 * UNIT * num + d * d) // (2 * d * d)


def _arm(predictions, actual, index, rows, low):
    """Accumulate per-source differentials and descriptive loss/error totals."""
    name = ARMS[index]
    totals, sign_totals, misses = [0] * 6, [0] * 4, [0] * 6
    joint_total = joint_misses = low_errors = low_loss = 0
    modes = bytearray()
    cache = {}
    for i, (p, y) in enumerate(zip(predictions, actual, strict=True)):
        p = tuple(p)
        _require(len(p) == 16 and all(type(x) is int and x >= 0 for x in p)
                 and sum(p) > 0, 'invalid joint forecast')
        if p not in cache:
            cache[p] = _marginals(p)
        pairs, signs = cache[p]
        joint_total += _loss(p, y)
        joint_misses += p.index(max(p)) != y
        for j, marginal in enumerate(signs):
            sign_totals[j] += _loss(marginal, (y >> j) & 1)
        # First 18 columns are six times each question difference vs U.
        # Remaining columns are arm totals. Both use the same denominator.
        obs = rows[i // 2]
        for c, ((a, b), marginal) in enumerate(zip(PAIRS, pairs)):
            answer = _pair(y, a, b)
            loss = _loss(marginal, answer)
            mode = marginal.index(max(marginal))
            if name in PRIMARY:
                modes.append(mode)
                obs[6 * index + c] += 6 * loss
            elif name == 'U':
                for j in range(3):
                    obs[6 * j + c] -= 6 * loss
            obs[18 + index] += loss
            totals[c] += loss
            misses[c] += mode != answer
            if low is not None and low[i]:
                low_loss += loss
                low_errors += mode != answer
    arm = dict(pair_totals=totals, sign_totals=sign_totals, joint_total=joint_total,
               total=sum(totals), pair_misses=misses, joint_misses=joint_misses)
    if low is not None:
        arm.update(low_support_pair_misses=low_errors, low_support_total=low_loss)
    return arm, modes


def _bootstrap(rows):
    """Return the simultaneous radius and 10,000 resampled arm totals."""
    _require(_library is not None, 'call load(path) before scoring')
    n = len(rows)
    _require(0 < n <= 13730 and all(len(r) == WIDTH for r in rows),
             'invalid bootstrap input shape')
    _require(all(-24 * UNIT <= v <= 24 * UNIT for r in rows for v in r),
             'paired source total out of range')
    flat = (ct.c_int64 * (n * WIDTH))(*chain.from_iterable(rows))
    result = (ct.c_int64 * (REPS * WIDTH))()
    status = _library.distill158_boot(flat, n, WIDTH, result, REPS)
    _require(status == 0, 'invalid bootstrap shape or range')
    observed = [sum(col) for col in zip(*rows)]
    deviations = []
    draws = []
    for start in range(0, len(result), WIDTH):
        draw = result[start:start + WIDTH]
        delta = [draw[j] - observed[j] for j in range(21)]
        # Coordinate 18 is Protect's total. Only its paired differences
        # against Mean and Ward enter the simultaneous band, never levels.
        delta[18:] = [delta[18] - delta[19], delta[18] - delta[20]]
        deviations.append(max(map(abs, delta)))
        draws.append(draw[18:])
    deviations.sort()
    return deviations[9499], dict(zip(ARMS, zip(*draws)))


def _differences(arms, draws, reference):
    differences = {}
    for name in ARMS:
        if name == reference:
            continue
        delta = sorted(a - b for a, b in zip(draws[name], draws[reference]))
        differences[name] = dict(estimate=arms[name]['total'] - arms[reference]['total'],
                                 lower=delta[249], upper=delta[9749])
    return differences


def _worst(values):
    high = max(values)
    return [i for i, v in enumerate(values) if v == high]


def _control(p, c, modes, changed, r, margin, rehearsal_tie):
    gain = c['damage'] - p['damage']
    cost = p['total'] - c['total']
    lower, upper = gain - 2 * r, cost + r
    point = gain >= margin and cost <= margin
    confidence = lower > 0 and upper <= margin
    if changed is None or changed == 0 or rehearsal_tie:
        verdict = 'no_test'
    elif not point:
        verdict = 'fail'
    elif not confidence:
        verdict = 'inconclusive'
    else:
        verdict = 'pass'
    changed_modes = [sum(a != b for a, b in zip(modes[0][j::6], modes[1][j::6]))
                     for j in range(6)]
    gaps = [6 * (a - b) for a, b in zip(p['pair_totals'], c['pair_totals'])]
    return dict(verdict=verdict, partition_changes=changed, rehearsal_tie=rehearsal_tie,
                damage_gain=gain,
                gain_lower=lower, mean_cost=cost, cost_upper=upper, point_ok=point,
                uncertainty_ok=confidence, protect_minus_control_by_question=gaps,
                worst_absolute_gap_questions=_worst(list(map(abs, gaps))),
                changed_by_question=changed_modes, changed_answers=sum(changed_modes))


def _ratio_pass(values, factor):
    if values is None:
        return None
    _require(all(type(values[k]) is int and values[k] > 0 for k in ('protect', 'teacher')),
             'expected positive integer deployment measurements')
    return factor * values['protect'] <= values['teacher']


def score(predictions, actual, *, partition_changes=None, support=None, low_n=10,
          payload_bytes=None, time_ns=None, standalone=None, rehearsal=False,
          rehearsal_ties=()):
    """Score consecutive window pairs. Input rows are 16 nonnegative integer counts.

    partition_changes counts changed spelling co-memberships vs each control.
    support is the fit count for each held-out window's spelling, including 0.
    payload_bytes includes metadata and time_ns supplies the median duration
    in nanoseconds for a whole pass over each matching batch. rehearsal_ties
    lists controls with no partition change in the fit-only rehearsal.
    The same resampling seed is restarted independently at both stages.
    """
    w = len(actual)
    _require(0 < w <= 2 * 13730 and w % 2 == 0, 'two windows per source required')
    _require(set(predictions) == set(ARMS) and all(len(x) == w for x in predictions.values()),
             'missing or misaligned forecasts')
    _require(all(type(y) is int and 0 <= y < 16 for y in actual), 'invalid truth')
    _require(set(rehearsal_ties) <= set(PRIMARY[1:]), 'unknown tied control')
    _require(type(rehearsal) is bool and (standalone is None or type(standalone) is bool),
             'incorrect stage or standalone flag')
    if partition_changes is not None:
        _require(all(type(partition_changes[k]) is int and 0 <= partition_changes[k] <= 32640
                     for k in PRIMARY[1:]), 'invalid partition comparison')
    low = None
    if support is not None:
        _require(len(support) == w and all(type(x) is int and x >= 0 for x in support)
                 and type(low_n) is int and low_n >= 0, 'invalid support')
        low = [x <= low_n for x in support]
    n, den = w // 2, 6 * w
    rows = [[0] * WIDTH for _ in range(n)]
    arms, modes = {}, {}
    for i, name in enumerate(ARMS):
        arms[name], modes[name] = _arm(predictions[name], actual, i, rows, low)
    for arm in arms.values():
        damage = [6 * (a - b) for a, b in
                  zip(arm['pair_totals'], arms['U']['pair_totals'])]
        arm.update(damage_by_question=damage, damage=max(damage),
                   worst_questions=_worst(damage))
    r, draws = _bootstrap(rows)
    differences = {'minus_' + ref: _differences(arms, draws, ref)
                   for ref in ('teacher', 'U', 'protect')}
    margin = den * (UNIT // 1000)
    controls = {}
    for name in PRIMARY[1:]:
        changed = None if partition_changes is None else partition_changes[name]
        controls[name] = _control(arms['protect'], arms[name], (modes['protect'], modes[name]),
                                  changed, r, margin, name in rehearsal_ties)
    statuses = {c['verdict'] for c in controls.values()}
    primary = next(k for k in ('no_test', 'fail', 'inconclusive', 'pass') if k in statuses)
    if n < 2000:
        primary = 'insufficient_coverage'
    direct = {}
    for name in DIRECT:
        gain = differences['minus_protect'][name]
        direct[name] = dict(**gain, passed=gain['estimate'] >= margin and gain['lower'] > 0)
    eligible = n >= 2000 and not rehearsal
    established = eligible and all(d['passed'] for d in direct.values())
    gap = differences['minus_teacher']['protect']
    size_ok, speed_ok = _ratio_pass(payload_bytes, 8), _ratio_pass(time_ns, 2)
    loss_ok = gap['estimate'] <= 2 * margin
    smaller = eligible and size_ok is True and standalone is True and loss_ok
    replacement = dict(smaller=smaller, faster=smaller and speed_ok is True,
                       standalone=standalone, size_8x=size_ok, speed_2x=speed_ok,
                       within_loss_limit=loss_ok, protect_minus_teacher=gap)
    for label, values in [('median_batch_ns', time_ns), ('payload_bytes', payload_bytes)]:
        if values is not None:
            replacement[label] = {k: values[k] for k in ('protect', 'teacher')}
    result = dict(originals=n, windows=w, rehearsal=rehearsal,
                  eligible_for_claims=eligible, unit=UNIT, den=den,
                  pairs=[list(pair) for pair in PAIRS],
                  r=r, two_r=2 * r, margin=margin, arms=arms,
                  bootstrap=dict(seed=15804, rng='mt19937_64 rejection modulo n',
                                 replicates=REPS, simultaneous_coordinates=20,
                                 radius_rank=9500, paired_percentile_ranks=[250, 9750]),
                  primary=primary, vs_controls=controls, differences=differences,
                  vs_direct=direct, teacher_benefit='established' if established else 'unestablished',
                  replacement=replacement)
    if low is not None:
        result.update(low_support_max=low_n, low_support_windows=sum(low),
                      fallback_windows=sum(x == 0 for x in support))
    return result


def checks():
    """Artificial cases only. Raise even under python -O or g++ -DNDEBUG."""
    _require(_loss((61, 1, 1, 1), 0) == 2929688, 'half-unit rounding')
    for p in [(1, 0), (1, 1, 1, 1), (61, 1, 1, 1), (1, 1 << 91, 3, 11),
              tuple(range(16))]:
        d = sum(p)
        for y in range(len(p)):
            num = sum((x - d * (i == y)) ** 2 for i, x in enumerate(p))
            err = _loss(p, y) * d**2 - UNIT * num
            _require(-d**2 < 2 * err <= d**2, 'rounding error exceeds half a unit')

    def point(y):
        return tuple(int(k == y) for k in range(16))

    # A single bit at each position also distinguishes reversed packing.
    for y in range(16):
        pairs, signs = _marginals(point(y))
        bits = [(y >> i) & 1 for i in range(4)]
        _require([row.index(1) for row in signs] == bits, 'sign marginal')
        _require([row.index(1) for row in pairs] ==
                 [a + 2 * b for a, b in combinations(bits, 2)], 'pair marginal')
    first = [7 if k % 4 in (0, 3) else 1 for k in range(16)]
    second = [9 if k in (0, 15) else 1 for k in range(16)]
    for counts, expected in [(first, [9, 0, 0, 0, 0, 0]), (second, [4] * 6)]:
        for row, numerator in zip(_marginals(counts)[0], expected):
            d = sum(row)
            _require(64 * sum((4 * x - d) ** 2 for x in row) == numerator * (4 * d)**2,
                     'separating example')

    # One error per source but in opposite windows. Window-level resampling
    # would wrongly give nonzero uncertainty here. An all-way tie predicts 0.
    right, wrong, uniform = point(0), point(15), (1,) * 16
    pred = {k: [right, wrong, wrong, right] for k in ARMS}
    pred.update(protect=[right] * 4, prior=[uniform] * 4, U=[wrong] * 4)
    changes = dict(mean=1, ward=2)
    a = score(pred, [0] * 4, partition_changes=changes, support=[0, 10, 11, 19],
              payload_bytes=dict(protect=2, teacher=16), time_ns=dict(protect=3, teacher=6),
              standalone=True, rehearsal=True)
    scale = a['den'] * UNIT
    _require(a['r'] == 0 and a['arms']['protect']['damage'] == -2 * scale,
             'paired source or signed damage')
    _require(a['low_support_windows'] == 2 and a['fallback_windows'] == 1 and
             a['arms']['mean']['low_support_pair_misses'] == 6, 'support boundaries')
    _require(a['arms']['prior']['pair_misses'] == [0] * 6 and
             a['arms']['prior']['sign_totals'] == [2 * UNIT] * 4 and
             a['arms']['prior']['joint_total'] == 15 * UNIT // 4, 'joint, sign, tie')
    _require(all(c['verdict'] == 'pass' and c['damage_gain'] == scale and
                 c['changed_by_question'] == [2] * 6 for c in a['vs_controls'].values()),
             'primary estimates')
    _require(a['primary'] == 'insufficient_coverage' and not a['eligible_for_claims']
             and a['replacement']['size_8x'] and a['replacement']['speed_2x']
             and not a['replacement']['smaller'], 'claim eligibility')
    _require(all(c['passed'] and c['lower'] == scale for c in a['vs_direct'].values())
             and a['teacher_benefit'] == 'unestablished', 'direct estimates')

    # Two sources. Against U the largest coordinate deviation is 1, but
    # Protect minus Mean is +/-2 when both resampled indices coincide.
    pred = {k: [right, right, wrong, wrong] for k in ARMS}
    pred.update(protect=[wrong, wrong, right, right], U=[uniform] * 4)
    b = score(pred, [0] * 4, partition_changes=changes, rehearsal_ties=('ward',))
    _require(b['r'] == 2 * scale and b['two_r'] == 4 * scale and
             b['replacement']['protect_minus_teacher'] ==
             dict(estimate=0, lower=-2 * scale, upper=2 * scale), 'simultaneous radius')
    _require(b['vs_controls']['ward']['verdict'] == 'no_test'
             and b['vs_controls']['ward']['partition_changes'] == 2
             and b['vs_controls']['mean']['verdict'] == 'fail', 'rehearsal carry-over')
    # Exact decision boundaries, including strict positivity of the gain bound.
    p = dict(damage=0, total=9, pair_totals=[0] * 6)
    c = dict(damage=10, total=0, pair_totals=[0] * 6)
    for changed, radius, verdict in [(0, 0, 'no_test'), (1, 1, 'pass'), (1, 2, 'inconclusive')]:
        _require(_control(p, c, (b'', b''), changed, radius, 10, False)['verdict'] == verdict,
                 'control mean bound')
    _require(_control(dict(p, total=0), c, (b'', b''), 1, 5, 10, False)['verdict']
             == 'inconclusive', 'control gain bound')
