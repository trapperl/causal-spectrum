"""027, 029, 030. Learn combinations, find conserved quantities, check identities."""
from itertools import combinations
from math import gcd

import numpy as np

from glide_experiment import _count
from glide_scene import stream
import scientist_model as sm


STUDIES = ('027', '029', '030')
MIX = ('sparse', 'linear', 'one', 'dense')
ENERGY = ('selected', 'circle', 'axis', 'full')
GROUPS = {
    '027': dict(transfer=MIX, close=MIX, additive=MIX, support=MIX, simple=MIX),
    '029': dict(conserved=ENERGY, reject=ENERGY, shape=ENERGY, joint=ENERGY,
                compact=ENERGY),
    '030': dict(proved=('search', 'small'), numeric=('search', 'small'),
                reject=('exact', 'numeric'), joint=('exact', 'numeric'),
                changed_coefficient=('exact', 'numeric')),
}


def comparisons(study):
    return {'027': 112, '029': 12, '030': 128}[study]


def _counts(arm_names, answers):
    return {arm: _count(answers[:, j]) for j, arm in enumerate(arm_names)}


# 027. Reuse 024's rational representation. Generate the dictionary, not a
# list of permitted combined laws. Odd total degrees preserve odd responses.
TERMS = tuple((k-i, i) for k in (1, 3, 5) for i in range(k+1))
SUPPORTS = tuple((0, 1)+s for k in range(3) for s in combinations(range(2, len(TERMS)), k))
MASK = np.array([[j in s for j in range(len(TERMS))] for s in SUPPORTS])
PAIRS = tuple(j for j, powers in enumerate(TERMS) if min(powers) > 0)


def combine(u, v, weights):
    """Apply a learned rule to two arrays of normalized residuals."""
    if len(weights) != len(TERMS):
        raise ValueError('Expected 12 coefficients')
    return sum(w*u**a*v**b for w, (a, b) in zip(weights, TERMS))


def _design(rng, n, pairs):
    # Each pair is a fresh mixture of the same three compressed primitives.
    primitive = np.stack([sm.evaluate(sm.compress(np.sin(k*np.pi*sm.GRID)))
                          for k in (1, 2, 3)])
    shapes = rng.normal(size=(n, 2, pairs, 3)) @ primitive
    shapes /= np.maximum(1e-10, abs(shapes).max(axis=-1, keepdims=True))
    shapes *= rng.uniform(.62, 1., (n, 2, pairs, 1))
    u, v = shapes[:, :, :, 1:31:2].reshape(n, 2, -1).transpose(1, 0, 2)
    return np.stack([u**a*v**b for a, b in TERMS], axis=-1)


def _mix_fit(x, y, val, target, rank):
    # Solve all 56 residual regressions. Masked-out columns have zero RHS.
    design = x.swapaxes(1, 2)
    gram, rhs = design @ x, design @ y[..., None]
    masked = gram[:, None]*MASK[None, :, :, None]*MASK[None, :, None, :]
    w = np.linalg.solve(masked+.005*np.eye(len(TERMS)),
                        rhs[:, None]*MASK[None, :, :, None])[..., 0]
    # Equal penalty per extra monomial. Ties follow enumeration order.
    error = rank(w @ val.swapaxes(1, 2), target)
    criterion = error + (MASK.sum(1)-2)*int(round(.004**2*4096**2*val.shape[1]))
    best = criterion.argmin(1)
    one = criterion[:, :11].argmin(1)
    dense = np.linalg.solve(gram+.005*np.eye(len(TERMS)), rhs)[..., 0]
    rows = np.arange(len(x))
    return np.stack((w[rows, best], w[:, 0], w[rows, one], dense), axis=1)


def _mix(base, n, rank, guard):
    rng = stream(base, 7100)
    x, val, test = [_design(stream(base, 7101+i), n, p) for i, p in enumerate((4, 3, 5))]
    rows = np.arange(n)
    true = np.zeros((n, len(TERMS)))
    true[:, :2] = rng.uniform(.18, .45, (n, 2))
    # Two distinct interactions drawn without replacement. Only the simulator
    # knows this constraint. Search also considers pure powers and shorter laws.
    cols = np.asarray(PAIRS)[rng.random((n, len(PAIRS))).argsort(1)[:, :2]]
    true[rows[:, None], cols] = rng.uniform(.22, .48, (n, 2))*rng.choice([-1, 1], (n, 2))
    control = true.copy()
    control[:, 2:] = 0
    noise = rng.normal(0., .013, x.shape[:2])
    extra = rng.normal(0., .013, val.shape[:2])
    metrics = {}
    for tag, law in [('transfer', true), ('additive', control)]:
        guard()
        w = _mix_fit(x, (x @ law[..., None])[..., 0]+noise, val,
                     (val @ law[..., None])[..., 0]+extra, rank)
        error = (w-law[:, None]) @ test.swapaxes(1, 2)
        metrics[tag] = _counts(MIX, np.sqrt(np.mean(error**2, 2)) <= .025)
        metrics['support' if tag == 'transfer' else 'simple'] = _counts(
            MIX, ((w != 0) == (law[:, None] != 0)).all(2))
        if tag == 'transfer':
            metrics['close'] = _counts(MIX, abs(error) <= .025)
            model = dict(terms=[list(p) for p in TERMS], weights=w[0, 0].tolist())
    return metrics, model


# 029 and 030. Learn on observed paths. The simulator map is used only for
# generating samples and, after proposals have been fixed, formal verification.
BASIS = ('x^2', 'x*y', 'y^2', 'x', 'y')


def _maps(base, n):
    rng = stream(base, 7200)
    p, q = rng.integers(2, 10, (2, n))
    a, b = rng.integers(-2, 3, (2, n))
    # x' = x + (p/6)(y-b/2), y' = y - (q/6)(x'-a/2)
    m = np.empty((n, 2, 3), np.int64)
    m[:, 0] = np.stack((np.full(n, 72), 12*p, -6*p*b), axis=1)
    m[:, 1] = np.stack((-12*q, 72-2*p*q, 6*q*a+p*q*b), axis=1)
    return m


def _paths(base, part, maps, paths, length, noise):
    rng = stream(base, part)
    state = rng.uniform(-1., 1., (len(maps), paths, 2))
    result = [state]
    for _ in range(length):
        state = state @ maps[:, :, :2].swapaxes(1, 2)+maps[:, None, :, 2]
        result.append(state)
    observed = np.stack(result, axis=2)
    return observed + rng.normal(0., noise, observed.shape)


def _lift(paths):
    x, y = paths[..., 0], paths[..., 1]
    return np.stack((x*x, x*y, y*y, x, y), axis=-1)


def _null(lifted, cols):
    # Eigenvector of least within-orbit variation. Omit the trivial constant.
    d = lifted-lifted.mean(2, keepdims=True)
    a = d.reshape(len(d), -1, 5)[:, :, list(cols)]
    vec = np.linalg.eigh(a.swapaxes(1, 2) @ a)[1][:, :, 0]
    out = np.zeros((len(a), 5))
    out[:, list(cols)] = vec
    pivot = out[np.arange(len(a)), abs(out).argmax(1)]
    return out/pivot[:, None]


def _variation(candidates, lifted):
    # Across-orbit spread fixes scale. Degenerate fits get the worst score.
    n, p, t, _ = lifted.shape
    values = (candidates @ lifted.reshape(n, -1, 5).swapaxes(1, 2)).reshape(n, -1, p, t)
    spread = np.std(values.mean(3), 2)
    shift = values-values.mean(3, keepdims=True)
    norm = shift/np.maximum(1e-9, spread[:, :, None, None])
    return np.clip(np.where(spread[:, :, None, None] > 1e-8, norm, 100.), -100., 100.).reshape(n, -1, p*t)


def _candidates(train):
    circle = np.tile([1., 0., 1., 0., 0.], (len(train), 1))
    return np.stack([circle]+[_null(train, c) for c in (
        (3, 4), (0, 2), (0, 1, 2), (0, 2, 3, 4), (0, 1, 2, 3, 4))], axis=1)


def _discover(train, val, rank):
    proposals = _candidates(_lift(train))
    diff = _variation(proposals, _lift(val))
    costs = rank(diff, np.zeros((len(train), diff.shape[-1])))
    # Modest cost per additional coefficient to break near ties.
    best = (costs+np.array([0, 1, 1, 2, 3, 4])*round(diff.shape[-1]*(.003*4096)**2)).argmin(1)
    rows = np.arange(len(train))
    picks = np.stack([best, np.zeros_like(best), np.full_like(best, 4), np.full_like(best, 5)], 1)
    return proposals[rows[:, None], picks], costs[rows[:, None], picks] <= diff.shape[-1]*(.04*4096)**2


def _motions(base, n):
    """Mix kick–drift maps with rotations in equal or unequal coordinate scales."""
    matrix = _maps(base, n)/72.
    center = np.linalg.solve(np.eye(2)-matrix[:, :, :2], matrix[:, :, 2:])[..., 0]
    h, k = matrix[:, 0, 1], -matrix[:, 1, 0]
    quadratic = np.stack((k, h*k, h), axis=1)
    rng = stream(base, 7204)
    group = rng.permutation(n) % 4
    rot = group < 2
    theta = rng.uniform(.45, 2.1, n)
    ratio = np.where(group == 0, 1., rng.uniform(1.4, 2., n))
    center[group == 0] = 0.
    c, s = np.cos(theta), np.sin(theta)
    linear = np.stack((c, -s*ratio, s/ratio, c), axis=1).reshape(n, 2, 2)
    matrix[rot, :, :2] = linear[rot]
    matrix[rot, :, 2] = (center-(linear @ center[:, :, None])[:, :, 0])[rot]
    quadratic[rot, 0], quadratic[rot, 1], quadratic[rot, 2] = 1., 0., ratio[rot]**2
    a, b, d = quadratic.T
    u, v = center.T
    exact = np.column_stack((quadratic, -2*a*u-b*v, -2*d*v-b*u))
    return matrix, center, exact, rot


def _energy(base, n, rank, guard):
    matrix, center, exact, rot = _motions(base, n)
    results = {}
    for damped in (False, True):
        guard()
        maps = matrix.copy()
        if damped:
            # Contract every deviation from the fixed point, retaining its center.
            maps = .95*maps
            maps[:, :, 2] += .05*center
        train = _paths(base, 7201, maps, 8, 12, .006)
        val = _paths(base, 7202, maps, 6, 10, .006)
        proposed, accepted = _discover(train, val, rank)
        if damped:
            reject = ~accepted
            results['reject'] = _counts(ENERGY, reject)
        else:
            test = _paths(base, 7203, maps, 12, 48, 0.)
            error = _variation(proposed, _lift(test))
            good = accepted & (np.mean(error**2, 2) <= .04**2)
            results['conserved'] = _counts(ENERGY, good)
            # Recover benchmark quadratic up to scale and sign, scoring only.
            results['compact'] = _counts(ENERGY, (good & (np.count_nonzero(proposed, 2) < 5))[rot])
            cosine = abs((proposed*exact[:, None]).sum(2))
            cosine /= np.linalg.norm(proposed, axis=2)*np.linalg.norm(exact, axis=1)[:, None]
            results['shape'] = _counts(ENERGY, accepted & (cosine >= .995))
            model = dict(terms=list(BASIS), weights=proposed[0, 0].tolist(),
                         accepted=bool(accepted[0, 0]))
    results['joint'] = _counts(ENERGY, good & reject)
    return results, model


def certificate(matrix, denominator, weights):
    """All coefficients of D² [H(x',y')−H(x,y)], computed with Python integers."""
    m = np.asarray(matrix, dtype=object)
    w = np.asarray(weights, dtype=object)
    values = [denominator, *m.flat, *w.flat]
    if (m.shape != (2, 3) or w.shape != (5,) or
            any(type(x) is not int and not isinstance(x, np.integer) for x in values)
            or denominator <= 0 or not any(w)):
        raise ValueError('Expected a rational affine map and a nonzero integer polynomial')
    d = int(denominator)
    a, b, c, u, v = map(int, w)
    p, q, r, s, t, z = map(int, m.flat)
    return [
        a*p*p + b*p*s + c*s*s - d*d*a,
        2*a*p*q + b*(p*t+q*s) + 2*c*s*t - d*d*b,
        a*q*q + b*q*t + c*t*t - d*d*c,
        2*a*p*r + b*(p*z+r*s) + 2*c*s*z + d*(u*p+v*s) - d*d*u,
        2*a*q*r + b*(q*z+r*t) + 2*c*t*z + d*(u*q+v*t) - d*d*v,
        a*r*r + b*r*z + c*z*z + d*(u*r+v*z),
    ]


def verify_proof(proof):
    """Check the submitted identity against the explicit map in the proof."""
    if proof['terms'] != list(BASIS):
        raise ValueError('Wrong basis')
    residue = certificate(proof['matrix'], proof['denominator'], proof['weights'])
    return residue == proof['residue'] and not any(residue)


def _integer_proposals(train, val, rank):
    learned = _null(_lift(train), range(5))
    grid = np.arange(1, 129)
    guesses = np.rint(learned[:, None]*grid[None, :, None]).astype(np.int64)
    change = _variation(guesses, _lift(val))
    score = rank(change, np.zeros((len(train), change.shape[-1])))
    best = np.stack([score.argmin(1), score[:, :16].argmin(1)], axis=1)
    return guesses[np.arange(len(train))[:, None], best]


def _numeric(maps, denominator, states, weights):
    """Finite tolerance audit at sampled points, deliberately distinct from proof."""
    y = (states @ maps[:, :, :2].swapaxes(1, 2)+maps[:, None, :, 2])/denominator
    delta = _lift(y)-_lift(states)
    change = (delta * weights[:, None]).sum(2)/np.linalg.norm(weights, axis=1)[:, None]
    return abs(change).max(1) < .001


def _proof(base, n, rank, guard):
    matrix = _maps(base, n)
    train = _paths(base, 7300, matrix/72., 8, 12, .0001)
    val = _paths(base, 7301, matrix/72., 8, 9, 0.)
    proposed = _integer_proposals(train, val, rank)
    guard()
    samples = stream(base, 7302).uniform(-1., 1., (n, 48, 2))
    near = matrix*65536
    near[:, 0, 0] += 1
    d = 72*65536
    edit = proposed[:, 0]*65536
    edit[:, 0] += 1
    ok = np.zeros((n, 2), bool)
    wrong_map, wrong_law = np.zeros((2, n), bool)
    for i, (m, pair) in enumerate(zip(matrix, proposed)):
        if i % 32 == 0:
            guard()
        ok[i] = [not any(certificate(m, 72, w)) for w in pair]
        wrong_map[i] = any(certificate(near[i], d, pair[0]))
        wrong_law[i] = any(certificate(m, 72, edit[i]))
    numeric = np.stack([_numeric(matrix, 72, samples, w)
                        for w in (proposed[:, 0], proposed[:, 1])], axis=1)
    reject = ~_numeric(near, d, samples, proposed[:, 0])
    altered = ~_numeric(matrix, 72, samples, edit)
    counts = dict(proved=_counts(('search', 'small'), ok),
                  numeric=_counts(('search', 'small'), numeric),
                  reject=dict(exact=_count(wrong_map), numeric=_count(reject)),
                  joint=dict(exact=_count(ok[:, 0] & wrong_map & wrong_law),
                             numeric=_count(numeric[:, 0] & reject & altered)),
                  changed_coefficient=dict(exact=_count(wrong_law), numeric=_count(altered)))
    # Export the first proposal regardless of whether it passed.
    weights = proposed[0, 0].tolist()
    factor = gcd(*weights)
    weights = [v//factor for v in weights]
    model = dict(terms=list(BASIS), weights=weights, matrix=matrix[0].tolist(), denominator=72,
                 residue=certificate(matrix[0], 72, weights), proved=bool(ok[0, 0]))
    return counts, model


def run(study, base, n, rank, guard, trace=None):
    if study not in STUDIES or n <= 0:
        raise ValueError('Unknown math experiment or empty batch')
    guard()
    fn = {'027': _mix, '029': _energy, '030': _proof}[study]
    totals, model = fn(base, n, rank, guard)
    if trace is not None:
        trace['first'] = model
    guard()
    return totals, model
