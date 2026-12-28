"""Private evaluator for 157, arms A, A2, A3. The learner has no imports from here."""
from hashlib import sha256
from itertools import product
import json
from random import Random
from time import process_time_ns

import groups157_meter as learner

ARMS = ('groups', 'scan', 'raw', 'random', 'zero', 'oracle')
CASES = ('physical', 'distractors', 'joint', 'null', 'k3', 'k4', 'k7', 'k12', 'two')


def sign(bits):
    return 1 - 2 * (bits.bit_count() & 1)


def physical(s, v, w, torque=0):
    return 3 * (1000 * torque - 280 * v + 100 * w + 93 * s * (v + w)**2)


def noise(d, rng):
    """One signed power of two per switch and per pair of a uniform matching."""
    single_negative = rng.getrandbits(d)
    heavy = rng.getrandbits(d)
    order = list(range(d))
    rng.shuffle(order)
    pairs = [((1 << i) | (1 << j), rng.choice((-2, -1, 1, 2)))
             for i, j in zip(order[::2], order[1::2])]
    constant = d + heavy.bit_count() + sum(w for _, w in pairs)

    def read(x):
        u = x ^ single_negative
        flips = u.bit_count() + (u & heavy).bit_count()
        flips += sum(w for mask, w in pairs if (mask & x).bit_count() == 1)
        return 2048 * (constant - 2 * flips)

    return read


class Fixture:
    def __init__(self, d, case, rng):
        self.d, self.case = d, case
        order = list(range(d))
        rng.shuffle(order)
        self.bits = [1 << i for i in order]
        self.flip = rng.getrandbits(d)
        self.support = sum(self.bits[:int(case[1:]) if case.startswith('k') else 3])
        self.other = sum(self.bits[3:6])
        self.b = self.bits[3]
        self.first = (self.support, self.coeff(self.support))
        self.truth = [self.first]
        if case == 'two':
            self.truth.append((self.other, self.coeff(self.other)))
        elif case == 'null':
            self.truth = []

    def coeff(self, mask):
        return 8 * 1116 * sign(self.flip & mask)

    def instrument(self, rng, changed=False, torque=0):
        """Fixed for an acquisition episode or for all eight corners of one cube."""
        extra = None if self.case in ('physical', 'joint') else noise(self.d, rng)
        a, i, j = self.bits[:3]

        def read(x):
            z = x ^ self.flip
            background = extra(x) if extra else 0
            if self.case.startswith('k') or self.case in ('two', 'joint'):
                v = sign(z & self.support)
                if self.case == 'two':
                    v += sign(z & self.other)
                return background + 1116 * v
            s, p, q = sign(z & a), sign(z & i), sign(z & j)
            v = p * ((3 + sign(z & self.b)) // 2) if changed else p
            y = physical(s, v, 2*q, torque)
            if self.case == 'null':
                y -= 1116 * s * p * q
            return background + y
        return read

    def repaired_truth(self):
        lo = self.first[1] * ((3 + sign(self.flip & self.b)) // 2)
        hi = self.first[1] * ((3 - sign(self.flip & self.b)) // 2)
        return (*self.first, self.b, lo, hi)

    def cube(self, rng, stratum):
        """Independent colors conditional on the stratum. Bits set mean negative."""
        order = list(self.bits[3:])
        x = rng.getrandbits(self.d)
        if stratum in ('old', 'new'):
            rng.shuffle(order)
            order.remove(self.b)
            order = order[self.d//4 - 1:]  # park b and d/4 - 1 others
            if bool((x ^ self.flip) & self.b) != (stratum == 'old'):
                x ^= self.b
        masks = [0, 0, 0]
        for bit in order:
            masks[rng.randrange(3)] |= bit
        while True:
            first = [rng.randrange(3) for _ in range(3)]
            if stratum == 'free' or (len(set(first)) == 3) == (stratum != 'dead'):
                break
        for i, bit in zip(first, self.bits[:3]):
            masks[i] |= bit
        return x, tuple(masks)


class Limit(Exception):
    """An acquisition arm must abstain when its budget is exhausted."""


class Meter:
    def __init__(self, d, fn, cap):
        self.limit, self.fn, self.cap = 1 << d, fn, cap
        self.cache = {}
        self.calls = 0

    def __call__(self, x):
        if self.calls >= self.cap:
            raise Limit()
        if type(x) is not int or not 0 <= x < self.limit:
            raise ValueError('invalid switch vector')
        self.calls += 1
        if x not in self.cache:
            self.cache[x] = self.fn(x)
        return self.cache[x]

    def costs(self):
        return dict(queries=self.calls, distinct=len(self.cache),
                    repeated=self.calls-len(self.cache), evaluations=len(self.cache))


def snapshot(model):
    if type(model) is not tuple or any(type(a) is not int for a in model):
        raise ValueError('model must contain only immutable integers')
    return json.dumps(model, separators=(',', ':')).encode('ascii')


def corners(x, masks):
    a, b, c = masks
    return (x, x ^ a, x ^ b, x ^ c, x ^ a ^ b, x ^ a ^ c, x ^ b ^ c, x ^ a ^ b ^ c)


def evaluate(fixture, models, rng, strata, changed=False):
    """R1. Each pure prediction gets only its restored tuple and one cube.
    Predictions for all arms are committed before the evaluator reads any corners.
    """
    frozen = {a: snapshot(m) for a, m in models.items()}
    digests = {a: sha256(b).hexdigest() for a, b in frozen.items()}
    records = {a: {'bytes': len(b), 'hash': digests[a], 'correct': 0,
                   'abs_error': 0, 'changed_from_zero': 0, 'abstain': 0,
                   'predict_ns': 0, 'strata': {}} for a, b in frozen.items()}
    labels = list(strata) * (64 // len(strata))
    rng.shuffle(labels)
    reads = distinct = 0
    for label in labels:
        x, masks = fixture.cube(rng, label)
        predictions = {}
        for a, data in frozen.items():
            m = tuple(json.loads(data))
            start = process_time_ns()
            predictions[a] = learner.predict(m, x, masks)
            records[a]['predict_ns'] += process_time_ns() - start
            if snapshot(m) != data or type(predictions[a]) is not int:
                raise ValueError('invalid prediction or altered model')
        read = Meter(fixture.d, fixture.instrument(rng, changed, rng.choice((-1, 1))), 8)
        y = [read(z) for z in corners(x, masks)]
        reads += read.calls
        distinct += len(read.cache)
        lower = sum(y[4:7]) - sum(y[1:4]) + y[0]
        observed = y[7] - lower
        expected = 0
        for support, n in fixture.truth:
            if all((mask & support).bit_count() % 2 for mask in masks):
                expected -= n * sign(x & support)
        if label == 'new':
            expected *= 2
        if observed != expected:
            raise ValueError('fixture disagreement on a held-out cube')
        for a, pred in predictions.items():
            r = records[a]
            sub = r['strata'].setdefault(label, {'n': 0, 'correct': 0, 'abs_error': 0})
            sub['n'] += 1
            error = abs(y[7] - (lower + pred))
            for counter in (r, sub):
                counter['correct'] += int(pred == observed)
                counter['abs_error'] += error
            r['changed_from_zero'] += int(pred != 0)
            r['abstain'] += int(models[a][0] == 0)
            if error and 'first_mismatch' not in r:
                r['first_mismatch'] = [label, pred, observed]
    for a, m in models.items():
        if sha256(snapshot(m)).hexdigest() != digests[a]:
            raise ValueError('model changed across scoring')
    # The judge reads one truth per corner for all paired comparisons.
    return records, dict(scoring_queries=reads, scoring_evaluations=distinct,
                         scoring_repeats=reads-distinct)


def measure(fixture, arm, fn, rng, cap, trace=None, old=None):
    read = Meter(fixture.d, fn, cap)
    start = process_time_ns()
    hit_limit = False
    try:
        if old is not None:
            model = (learner.repair(fixture.d, read, rng, old, trace)
                     if old[0] else (0, 0, 0, 0, 0))
        elif arm == 'oracle':
            model = learner.oracle(fixture.d, read, fixture.support)
        else:
            model = learner.fit(fixture.d, read, rng, arm, trace)
    except Limit:
        hit_limit = True
        model = (0, 0) if old is None else (*old, 0, old[1], old[1])
    elapsed = process_time_ns() - start
    support, coeff = model[:2]
    if fixture.case == 'null' and coeff != 0:
        raise ValueError('nonzero third-order contrast on a null meter')
    stats = dict(**read.costs(), fit_ns=elapsed, budget_miss=int(hit_limit),
                 addresses=int(any(support == t for t, _ in fixture.truth)),
                 exact=int(model in fixture.truth), proposed_size=support.bit_count(),
                 signed_eighths=coeff, abstained=int(not support), model=list(model))
    if old is not None:
        stats.update(addresses=int((support, model[2]) == (fixture.support, fixture.b)),
                     exact=int(model == fixture.repaired_truth()))
    return model, stats


def trial(d, case, seed, trace=False):
    """A2 uses its own draws but retains the linked A distractor addresses."""
    stream = Random(seed)
    def fresh():
        return Random(stream.getrandbits(256))

    fixture = Fixture(d, case, fresh())
    env = fixture.instrument(fresh())
    width = (d - 1).bit_length()
    extended = case.startswith('k') or case == 'two'
    cap = (512 + 12*width + 8*(9*(16+width)+16) if extended
           else 256 + 12*width)
    result = {'arms': {}, 'comparisons': {}}
    trace_log = [] if trace else None
    if trace:
        result['trace'] = trace_log
    models = {}
    main = 'unknown' if extended else 'groups'
    for arm in (('unknown',) if extended else ARMS):
        models[arm], stats = measure(fixture, arm, env, fresh(), cap,
                                     trace_log if arm == main else None)
        result['arms'][arm] = stats
    primary = result['arms'][main]
    if case.startswith('k'):
        primary['bytes'] = len(snapshot(models[main]))
        primary['hash'] = sha256(snapshot(models[main])).hexdigest()
        result['passed'] = bool(primary['exact'])
        return result

    held, cost = evaluate(fixture, models, fresh(),
                          ('free',) if extended else ('live', 'dead'))
    result.update(cost)
    for a, rec in held.items():
        result['arms'][a].update(rec)
        if a != main:
            result['comparisons'][a] = [held[main]['correct'], rec['correct']]
            if case != 'null':
                result['comparisons']['recovery_' + a] = [
                    primary['exact'], result['arms'][a]['exact']]
    if case == 'two':
        # No finding is ever called proof of completeness.
        result['incomplete'] = int(primary['correct'] < 64)
        result['passed'] = bool(primary['exact'] and result['incomplete'])
        return result
    if case == 'null':
        result['passed'] = models[main] == (0, 0) and primary['correct'] == 64
        if not result['passed']:
            raise ValueError('false detection on a null fixture')
    else:
        result['passed'] = bool(primary['exact'] and primary['correct'] == 64)
    if case == 'distractors':
        old = models[main]
        changed = fixture.instrument(fresh(), changed=True)
        repaired, stats = measure(fixture, 'repair', changed, fresh(),
                                  8*(1+16+width), trace_log, old=old)
        # Drop the new address, averaging its two learned rows with equal mass.
        pooled = (repaired[0], (repaired[3] + repaired[4]) // 2)
        if (repaired[3] + repaired[4]) % 2:
            raise ArithmeticError('inexact pooled numerator')
        answers, costs = evaluate(fixture, {'old': old, 'repair': repaired, 'pooled': pooled},
                                  fresh(), ('old', 'new'), changed=True)
        answers['repair'].update(stats)
        result['revision'] = dict(arms=answers, **costs,
            passed=bool(result['passed'] and stats['exact'] and answers['repair']['correct'] == 64),
            comparisons={a: [answers['repair']['correct'], answers[a]['correct']]
                         for a in ('old', 'pooled')})
    return result


def checks():
    """Deterministic development fixtures only. Never use private test keys here."""
    for s, p, q, torque in product((-1, 1), (-1, 1), (-1, 1), (-1, 0, 1)):
        if physical(s, p, 2*q, torque) != 3000*torque-840*p+600*q+1395*s+1116*s*p*q:
            raise AssertionError('specialization')
    for case in CASES:
        f = Fixture(16, case, Random(15701))
        fn = f.instrument(Random(15702))
        if case in ('physical', 'distractors', 'joint', 'null'):
            expected = f.first[1] if f.truth else 0
            if learner.oracle(16, fn, f.support) != (f.support, expected):
                raise AssertionError('wrong signed calibration')
        if case == 'distractors':
            model = f.repaired_truth()
            result, counts = evaluate(f, {'test': model}, Random(15703), ('old', 'new'), True)
            if result['test']['correct'] != 64 or counts['scoring_queries'] != 512:
                raise AssertionError('A2 oracle')
    meter = Meter(3, lambda z: z, 2)
    if meter(4) != 4 or meter(4) != 4 or meter.costs()['repeated'] != 1:
        raise AssertionError('cache')
    try:
        meter(0)
    except Limit:
        return
    raise AssertionError('budget')
