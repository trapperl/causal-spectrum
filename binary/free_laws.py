"""054–055. Mine coefficient ratios, then select evidence for weak velocity forces."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product

import numpy as np

from glide_experiment import _count
from glide_scene import stream
import pend_discover as pend


LABELS = tuple(out+' / '+t for t in pend.TERMS for out in ('shoulder', 'elbow'))+(
    'denominator / cos²(q)', 'denominator / cos²(r)', 'denominator / cos²(q+r)')
PAIRS = np.array(list(combinations(range(len(LABELS)), 2)), dtype=int)
RATIOS = tuple(sorted({F(a, b) for a in range(-4, 5) if a for b in range(1, 5)}))
K, CUTOFF, REPLICATE = 16, .10, .12
MINERS = ('pooled', 'single', 'shuffled', 'dense', 'unpenalized')
POLICIES = ('targeted', 'uniform', 'passive', 'speed', 'leverage', 'initial')
GROUPS = {
    '054': dict.fromkeys(('precision', 'replication', 'recall', 'nonunit', 'independent', 'false',
                          'factor_two'),
                         MINERS),
    '055': dict.fromkeys(('velocity', 'tight', 'ordinary', 'forecast', 'confirm', 'terms'),
                         POLICIES)
}
STUDIES = tuple(GROUPS)
ROUNDS, MENU, PANEL = 64, 32, 32
START = 256
VALID = 128


def comparisons(study):
    fits = pend.comparisons('051')
    # One library fit, plus either an independent replication or the pilot
    # and five updated fits. Two design criteria score MENU actions per round.
    return {'054': 2*fits, '055': (1+len(POLICIES))*fits+2*ROUNDS*MENU}[study]


def _matrix(law):
    w, d = law
    return np.column_stack((w.reshape(len(w), -1), d))


def _fit(base, n, part, rank):
    rng = stream(base, part)
    params = rng.uniform([.05, .10, .04], [.85, .46, .16], (n, 3))
    train = pend._samples(params, rng, 512, 'train')
    val = pend._samples(params, rng, 128, 'train')
    return pend.discover(train, val, rank)[0]


def discrepancy(x, y):
    """Symmetric fractional error. Absent coefficients supply no evidence."""
    scale = .5*(abs(x)+abs(y))
    return np.divide(abs(x-y), scale, out=np.full_like(scale, 2., dtype=float),
                     where=scale > 1.e-10)


def mine(fits, penalty=.02):
    """Blind to term meanings. For every column pair retain its best small fraction."""
    if fits.ndim != 2 or not np.isfinite(fits).all() or fits.shape[1] != len(LABELS):
        raise ValueError('Expected a finite matrix of fitted coefficients')
    i, j = PAIRS.T
    x, y = fits[:, i], fits[:, j]
    costs = np.stack([np.minimum(1., discrepancy(x, float(r)*y)).mean(0)
                      for r in RATIOS], axis=1)
    # Approximate description length in bits for the two reduced integers.
    costs += penalty*np.log2([abs(r.numerator)*r.denominator for r in RATIOS])
    scores = costs.min(1)
    winners = costs.argmin(1)
    order = np.argsort(scores, kind='stable')
    take = max(K, int((scores <= CUTOFF).sum()))
    ids, errors = [], []
    for k in order[:take]:
        r = RATIOS[winners[k]]
        ids.append([int(i[k]), int(j[k]), r.numerator, r.denominator])
        errors.append(float(scores[k]))
    return dict(ids=ids, errors=errors, accepted=int((scores <= CUTOFF).sum()))


def confirm(fits, ids):
    i, j, a, b = np.array(ids, dtype=int).T
    return discrepancy(b*fits[:, i], a*fits[:, j]) <= REPLICATE


# Evaluator only. The common multiplier A*D clears all rational coefficients
# of the reference acceleration law. No fitted equation uses this expansion.
def reference(p, f, g):
    """Exact numerators on the standard geometry, ordered as in LABELS."""
    a = F(4, 25)*(F(1, 3)+F(13, 20)+p)
    d = F(9, 100)*(F(13, 60)+p)
    h = F(3, 25)*(F(13, 40)+p)
    distal = F(981, 100)*F(3, 10)*(F(13, 40)+p)
    u = [1, -f, 0, F(981, 100)*F(2, 5)*(F(23, 20)+p), 0, distal, 0, 2*h, h]
    v = [0, 0, -g, 0, 0, distal, -h, 0, 0]
    plain = [(d*(x-y), (a+d)*y-d*x) for x, y in zip(u, v)]
    turn = [(-h*y, h*(2*y-x)) for x, y in zip(u, v)]
    row = [F(t) for pair in plain+turn for t in pair]
    return row+[F(0)]*(2*len(pend.TERMS)-len(row))+[F(0), -h*h, F(0)], a*d


@lru_cache(maxsize=1)
def certified():
    """All exact nonzero simple ratios. A 3 by 2 by 2 unisolvent grid suffices."""
    grid = product((F(1, 10), F(2, 5), F(4, 5)), (F(1, 5), F(2, 5)), (F(1, 20), F(3, 20)))
    rows = [reference(*pt)[0] for pt in grid]
    columns = list(zip(*rows))
    found = set()
    for i, j in combinations(range(len(columns)), 2):
        x, y = columns[i], columns[j]
        if not any(x) or not any(y):
            continue
        k = next(k for k, z in enumerate(y) if z)
        r = x[k]/y[k]
        if r in RATIOS and all(a == r*b for a, b in zip(x, y)):
            found.add((i, j, r.numerator, r.denominator))
    return frozenset(found)


def _independent(ids):
    """Rank of consistent nonzero ratio constraints by a spanning forest."""
    component = list(range(len(LABELS)))
    count = 0
    for i, j, _, _ in ids:
        x, y = component[i], component[j]
        if x != y:
            component = [x if k == y else k for k in component]
            count += 1
    return count


def _proportions(spec, test):
    exact = certified()
    top = spec['ids'][:K]
    accepted = set(map(tuple, spec['ids'][:spec['accepted']]))
    good = accepted & exact
    nonunit = {t for t in exact if abs(t[2]) != t[3]}
    # Secondary audit of the prior 051 observation. The miner sees neither
    # these names nor the target. This is one indicator per complete block.
    prior = (LABELS.index('shoulder / vw sin(r)'), LABELS.index('shoulder / w² sin(r)'), 2, 1)
    return dict(precision=_count([tuple(link) in exact for link in top]),
                replication=_count(confirm(test, top)),
                recall=dict(correct=len(good), n=len(exact)),
                nonunit=dict(correct=len(good & nonunit), n=len(nonunit)),
                independent=dict(correct=_independent(good), n=_independent(exact)),
                false=dict(correct=len(accepted-exact), n=len(PAIRS)),
                factor_two=_count([prior in good]))


def _mining(base, n, rank, guard, trace):
    pool = _fit(base, n, 54001, rank)
    guard()
    x = _matrix(pool['sparse'])
    permutation = stream(base, 54002).random(x.shape).argsort(axis=0)
    methods = [x, x[:1], np.take_along_axis(x, permutation, axis=0), _matrix(pool['dense'])]
    frozen = {name: mine(data) for name, data in zip(MINERS[:-1], methods, strict=True)}
    frozen['unpenalized'] = mine(x, 0.)
    guard()
    # New sensor samples on independently drawn mechanisms, after freezing all proposals.
    held = _matrix(_fit(base, n, 54003, rank)['sparse'])
    scores = {key: _proportions(spec, held) for key, spec in frozen.items()}
    if trace is not None:
        trace.update(fits=x.tolist(), held=held.tolist(), proposals=frozen)
    totals = {g: {name: scores[name][g] for name in MINERS} for g in GROUPS['054']}
    return totals, dict(study='054', labels=list(LABELS), top=K, cutoff=CUTOFF,
                        tolerance=REPLICATE, proposals=frozen['pooled'])


def _features(z, d):
    x, h = pend.dictionary(z)
    return x/(1.+h@d[:, :, None])


def _still(z):
    x = z.copy()
    x[..., 2:4] = 0.
    return x


def _geometry(pilot, initial, panel):
    """Fixed fitted support and denominator. Evaluation states never enter."""
    w, d = initial
    active = (w != 0.).any(2)[:, None]
    x = _features(pilot, d)*active
    gram = x.swapaxes(1, 2)@x+.1*np.eye(len(pend.TERMS))
    interest = (_features(panel, d)-_features(_still(panel), d))*active
    return active, d, interest, np.linalg.inv(gram)


def select(pilot, initial, panel, menu, rank, guard):
    """Choose an entire design before observing outcomes, with equal action budgets."""
    active, d, interest, v = _geometry(pilot, initial, panel)
    n, rounds = menu.shape[:2]
    chosen = {k: [] for k in ('targeted', 'leverage')}
    matrices = {k: v.copy() for k in chosen}
    for j in range(rounds):
        if j % 16 == 0:
            guard()
        z = menu[:, j]
        x = _features(z, d)*active
        for name, inv in matrices.items():
            a = x@inv
            scale = np.sqrt(1.+(x*a).sum(2, keepdims=True))
            if name == 'targeted':
                # Squared norm is the reduction in summed contrast variance.
                vec = (a/scale)@interest.swapaxes(1, 2)
            else:
                vec = x@np.linalg.cholesky(inv)
            score = rank(np.clip(vec, -900., 900.), np.zeros((n, vec.shape[2])))
            idx = score.argmax(1)
            chosen[name].append(z[np.arange(n), idx])
            delta = (a/scale)[np.arange(n), idx]
            updated = inv-delta[:, :, None]*delta[:, None, :]
            matrices[name] = .5*(updated+updated.swapaxes(1, 2))
    picks = {k: np.stack(value, axis=1) for k, value in chosen.items()}
    # The first menu entry is an independent uniform draw at each round.
    picks['uniform'] = menu[:, :, 0]
    picks['passive'] = picks['uniform'].copy()
    picks['passive'][:, :, 2:4] *= .15
    idx = (menu[:, :, :, 2:4]**2).sum(3).argmax(2)
    picks['speed'] = menu[np.arange(n)[:, None], np.arange(rounds)[None, :], idx]
    return picks


def _measure(params, z, noise):
    # One transition per selected reset, with shared noise across policies.
    observed = z.copy()
    observed[..., :4] += noise[0]
    y = pend.acceleration(params, z)+(noise[1][..., 2:]-noise[0][..., 2:])/pend.DT
    return observed, y


def _velocity_score(params, z, fits, contrast):
    true = pend.acceleration(params, z)
    still = _still(z)
    if contrast:
        true -= pend.acceleration(params, still)
    error = {}
    for k, (w, d) in fits.items():
        x = _features(z, d)
        if contrast:
            x -= _features(still, d)
        error[k] = np.sqrt(((x@w-true)**2).mean(1)/(true**2).mean(1)).max(1)
    return error


def _design(base, n, rank, guard, trace):
    # A fresh independent cohort provides noisy hypotheses for the confirmation
    # diagnostic. These hypotheses are not used to choose candidate actions.
    proposals = mine(_matrix(_fit(base, n, 55001, rank)['sparse']))
    top = proposals['ids'][:K]
    guard()
    rng = stream(base, 55002)
    params = rng.uniform([.05, .10, .04], [.85, .46, .16], (n, 3))
    pilot = pend._samples(params, rng, START, 'train')
    valid = pend._samples(params, rng, VALID, 'train')
    initial = pend.discover(pilot, valid, rank)[0]['sparse']
    design = stream(base, 55003)
    menu = design.uniform(-1., 1., (n, ROUNDS, MENU, 5))*[np.pi, np.pi, 4., 4., 0.]
    # Unlabeled target distribution provided to the design, with fresh test points below.
    panel = design.uniform(-1., 1., (n, PANEL, 5))*[np.pi, 1., 3., 3., 0.]
    panel[:, :, 1] = np.sign(panel[:, :, 1])*design.uniform(2.45, np.pi, (n, PANEL))
    picks = select(pilot[0], initial, panel, menu, rank, guard)
    noise = stream(base, 55004).normal(size=(2, n, ROUNDS, 4))*pend.ctrl.NOISE
    fits = dict(initial=initial)
    for method in POLICIES[:-1]:
        guard()
        extra = _measure(params, picks[method], noise)
        augmented = tuple(np.concatenate([a, b], axis=1) for a, b in zip(pilot, extra))
        fits[method] = pend.discover(augmented, valid, rank)[0]['sparse']
    # Scoring uses true laws and separate noiseless counterfactual pairs only here.
    test = stream(base, 55005)
    folded = pend._samples(params, test, 64, 'folded')
    ordinary = pend._samples(params, test, 64, 'forecast')
    total = _velocity_score(params, folded, fits, False)
    folded[:, :, 4] = 0.
    ordinary[:, :, 4] = 0.
    weak = _velocity_score(params, folded, fits, True)
    control = _velocity_score(params, ordinary, fits, True)
    expected = pend.expected_law(params)[0]
    rows = {g: {} for g in GROUPS['055']}
    for name in POLICIES:
        w, d = fits[name]
        rows['velocity'][name] = _count(weak[name] <= .1)
        rows['tight'][name] = _count(weak[name] <= .05)
        rows['ordinary'][name] = _count(control[name] <= .1)
        rows['forecast'][name] = _count(total[name] <= .1)
        rows['confirm'][name] = _count(confirm(_matrix((w, d)), top))
        rows['terms'][name] = _count(((w != 0.) == (expected != 0.)).all((1, 2)))
    if trace is not None:
        trace.update(chosen={k: v.tolist() for k, v in picks.items()},
                     velocity_error={k: v.tolist() for k, v in weak.items()},
                     top=top, truth=params.tolist())
    w, d = fits['targeted']
    return rows, dict(study='055', labels=list(LABELS), ids=top,
                      targeted=picks['targeted'][0].tolist(), law=w[0].tolist(),
                      denominator=d[0].tolist())


def run(study, base, n, rank, guard, trace=None):
    if study not in STUDIES or n < 16 or n % 16:
        raise ValueError('Expected 054 or 055 and a multiple of 16 systems')
    guard()
    fn = _mining if study == '054' else _design
    result = fn(base, n, rank, guard, trace)
    guard()
    return result
