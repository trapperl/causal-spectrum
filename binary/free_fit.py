"""056. Generate and fit a rational Fourier acceleration model from transitions."""
from itertools import product

import numpy as np

from batch_experiment import Ranker
from glide_experiment import _count
from glide_scene import stream


# Opposite frequencies give the same cosine and opposite sine.
FREQ = np.array([(i, j) for i, j in product(range(4), range(-3, 4))
                 if (i, j) > (0, 0) and i+abs(j) <= 3], dtype=int)
CUTS = (0., 2., 4., 7., 12.)
SIZE = 3+7*len(FREQ)
SCALE = 4.


def design(z):
    """Reflection-odd real Fourier polynomials. The last coordinate is a command."""
    v, w, u = np.moveaxis(z[..., 2:], -1, 0)
    phase = z[..., :2]@FREQ.T
    cosine = np.cos(phase)
    even = np.stack((np.ones_like(v), v*v, v*w, w*w), axis=-1)
    odd = np.stack((v, w, u), axis=-1)
    terms = np.concatenate((np.sin(phase)[..., None]*even[..., None, :],
                            cosine[..., None]*odd[..., None, :]), axis=-1)
    return np.concatenate((odd, terms.reshape((*z.shape[:-1], -1))), axis=-1), cosine


class Law:
    """Single-body acceleration callback. Complex inputs support complex-step Jacobians."""

    def __init__(self, weights, index, factor):
        self.weights = np.asarray(weights, float).copy()
        self.index, self.factor = int(index), float(factor)
        if (self.weights.shape != (SIZE, 2) or not np.isfinite(self.weights).all()
                or self.index not in range(-1, len(FREQ)) or not abs(self.factor) <= .95
                or (self.index == -1 and self.factor != 0.)):
            raise ValueError('Invalid law')
        rows = self.weights[3:].reshape(-1, 7, 2)
        active = np.any(rows != 0., axis=(1, 2))
        if self.index >= 0:
            active[self.index] = True
        self.freq = FREQ[active]
        self.position = np.count_nonzero(active[:self.index])
        self.coeff = rows[active].reshape(-1, 2)

    def __call__(self, z):
        z = np.asarray(z)
        if z.shape[-1:] != (5,):
            raise ValueError('Expected q, r, v, w, u')
        data = z.reshape(-1, 5)
        phase = data[:, :2]@self.freq.T
        s, c = np.sin(phase), np.cos(phase)
        v, w, u = data[:, 2:].T
        cols = np.empty((*phase.shape, 7), dtype=s.dtype)
        cols[:, :, 0] = s
        cols[:, :, 1] = s*(v*v)[:, None]
        cols[:, :, 2] = s*(v*w)[:, None]
        cols[:, :, 3] = s*(w*w)[:, None]
        cols[:, :, 4] = c*v[:, None]
        cols[:, :, 5] = c*w[:, None]
        cols[:, :, 6] = c*u[:, None]
        top = data[:, 2:]@self.weights[:3]+cols.reshape(len(data), len(self.coeff))@self.coeff
        if self.index >= 0:
            top /= 1.+self.factor*c[:, self.position, None]
        return top.reshape((*z.shape[:-1], 2))

    def export(self):
        return dict(weights=self.weights.tolist(), index=self.index, factor=self.factor)


def _inputs(pair):
    z, y = (np.asarray(v, float) for v in pair)
    if (z.ndim not in (2, 3) or z.shape[-1] != 5 or not z.size or
            y.shape != (*z.shape[:-1], 2) or not np.isfinite(z).all() or not np.isfinite(y).all()):
        raise ValueError('Expected finite state-action pairs and two acceleration responses')
    return (z[None], y[None]) if z.ndim == 2 else (z, y)


def _fit_basis(x, cos, y, index, mask):
    """Residualize a common denominator against separate supports for each output."""
    top = np.zeros((SIZE, 2))
    slope = np.zeros_like(top)
    numerator = denominator = 0.
    for j in range(2):
        use = mask[:, j]
        basis = x[:, use]
        rhs = np.stack((y[:, j], y[:, j]*cos[:, index]), axis=-1)
        co = np.linalg.solve(basis.T@basis+1.e-9*np.eye(basis.shape[1]), basis.T@rhs)
        top[use, j], slope[use, j] = co.T
        a, b = (rhs-basis@co).T
        numerator += a@b
        denominator += b@b
    c = 0. if index == -1 else np.clip(-numerator/max(denominator, 1.e-12), -.95, .95)
    return Law(top+c*slope, index, c)


def refit(source, train):
    """Keep one discovered support and harmonic. Estimate only target coefficients."""
    z, y = _inputs(train)
    if len(z) != 1:
        raise ValueError('Expected one body')
    return _fit_basis(*design(z[0]), y[0], source.index, source.weights != 0.)


def _dense(x, cos, y):
    """Try every harmonic as a shared divisor and include the unit divisor."""
    gram = x.T@x+1.e-9*np.eye(SIZE)
    product_y = (cos[:, :, None]*y[:, None]).reshape(len(y), -1)
    rhs = np.column_stack((y, product_y))
    co = np.linalg.solve(gram, x.T@rhs)
    residual = rhs-x@co
    a, b = residual[:, :2], residual[:, 2:].reshape(len(y), -1, 2)
    c = -np.einsum('ij,ikj->k', a, b)/np.maximum((b*b).sum(axis=(0, 2)), 1.e-12)
    c = np.clip(c, -.95, .95)
    weights = co[:, None, :2]+co[:, 2:].reshape(SIZE, -1, 2)*c[None, :, None]
    return [Law(co[:, :2], -1, 0.)]+[Law(weights[:, i], i, t) for i, t in enumerate(c)]


def _predict(bank, x, cos):
    numerator = x@np.column_stack([m.weights for m in bank])
    factors = np.array([m.factor for m in bank])
    denominator = 1.+cos[:, [m.index for m in bank]]*factors
    return (numerator.reshape(len(x), len(bank), 2)/denominator[:, :, None]).swapaxes(0, 1)


def _score(pred, target, rank):
    n, k = len(pred), len(pred[0])
    x = np.clip(np.asarray(pred).reshape(n, k, -1)/SCALE, -900., 900.)
    y = np.clip(target.reshape(n, -1)/SCALE, -900., 900.)
    return rank(x, y)


def _discover(train, valid, rank):
    z, y = _inputs(train)
    v, target = _inputs(valid)
    if len(z) != len(v) or z.shape[1] <= SIZE:
        raise ValueError('Provide more transitions than basis terms for each body')
    predicted, banks, tests = [], [], []
    for obs, labels, query in zip(z, y, v):
        dense = _dense(*design(obs), labels)
        terms = design(query)
        predicted.append(_predict(dense, *terms))
        banks.append(dense)
        tests.append(terms)
    indices = _score(predicted, target, rank).argmin(1)
    choices, predictions, penalties, controls = [], [], [], []
    for obs, labels, idx, bank, test in zip(z, y, indices, banks, tests):
        full = bank[idx]
        controls.append((full, bank[0]))
        x, cos = design(obs)
        residual = x@full.weights-labels*(1+cos[:, full.index, None]*full.factor)
        variance = np.square(residual).sum(0)/(len(x)-SIZE)
        gram = x.T@x+1.e-9*np.eye(SIZE)
        se = np.sqrt(np.linalg.inv(gram).diagonal()[:, None]*variance)
        support = [abs(full.weights) >= cut*se for cut in CUTS[1:]]
        candidates = [full]+[_fit_basis(x, cos, labels, full.index, mask) for mask in support]
        choices.append(candidates)
        predictions.append(_predict(candidates, *test))
        cost = 2.*variance.mean()*(4096/SCALE)**2
        penalties.append([np.count_nonzero(m.weights)*cost for m in candidates])
    select = (_score(predictions, target, rank)+np.array(penalties)).argmin(1)
    return [row[j] for row, j in zip(choices, select)], controls


def fit(train, valid, rank=None):
    """Return one acceleration callable per body, even for unbatched data."""
    return _discover(train, valid, Ranker() if rank is None else rank)[0]


# Everything below is the 056 benchmark. Fit, refit and Law never receive the
# physical parameters, the simulator or any of the evaluator's interventions.
STUDIES = ('056',)
METHODS = ('sparse', 'dense', 'direct', 'noisy')
GROUPS = {'056': dict.fromkeys(('forecast', 'standard', 'shifted', 'gravity', 'velocity',
                               'motor', 'rollout', 'support', 'denominator',
                               'precise', 'fast_precise', 'rollout_precise'), METHODS)}
TRAIN, VALID = 2048, 256


def comparisons(study):
    return 2*(1+len(FREQ)+len(CUTS))


def _reference(params, lengths):
    """Independent Fourier projection on uniform angular nodes, evaluation only."""
    from pend_discover import DT, step
    # At each angular node resolve constant, quadratic and linear responses via
    # a seven-point interpolation in velocity and torque.
    q = np.arange(16)*2*np.pi/16
    angle = np.array(list(product(q, q)))
    vw = np.array([[0., 0., 0.], [1., 0., 0.], [-1., 0., 0.], [0., 1., 0.],
                   [0., -1., 0.], [1., 1., 0.], [0., 0., 1.]])
    v, w, u = vw.T
    poly = np.column_stack((np.ones(7), v*v, v*w, w*w, v, w, u))
    z = np.broadcast_to(np.zeros(5), (len(angle), 7, 5)).copy()
    z[:, :, :2], z[:, :, 2:] = angle[:, None], vw
    nxt = step(params, lengths, z[:, :, :4], z[:, :, 4])
    acc = (nxt[:, :, 2:]-z[:, :, 2:4])/DT
    surface = (np.linalg.inv(poly)@acc).reshape(len(angle), -1)
    phase = angle@FREQ.T
    fourier = np.column_stack((np.ones(len(angle)), np.sin(phase), np.cos(phase)))
    transform = (fourier.T/(fourier*fourier).sum(0)[:, None])
    products = surface[:, None]*np.column_stack((np.ones(len(angle)), np.cos(phase)))[:, :, None]
    products = products.reshape(len(angle), -1)
    spectrum = transform@products
    tail = (products-fourier@spectrum).reshape(len(angle), -1, surface.shape[1])
    origin, candidates = tail[:, 0], tail[:, 1:]
    factors = (-np.einsum('ij,ikj->k', origin, candidates)
               /np.maximum(np.square(candidates).sum((0, 2)), 1.e-15))
    residue = origin[:, None]+factors[None, :, None]*candidates
    miss = np.square(residue).sum((0, 2))
    idx = int(miss.argmin())
    if miss[idx] > 1.e-13 or np.sum(miss < 1.e-13) != 1:
        raise ValueError('Reference projection did not resolve a unique frequency')
    spec = spectrum.reshape(len(transform), -1, 7, 2)
    co = spec[:, 0]+factors[idx]*spec[:, idx+1]
    weights = np.concatenate((co[0, 4:], np.concatenate(
        (co[1:1+len(FREQ), :4], co[1+len(FREQ):, 4:]), axis=1).reshape(-1, 2)))
    weights[abs(weights) < 1.e-8] = 0.
    return Law(weights, idx, factors[idx])


def _sample(base, params, lengths):
    from pend_discover import DT, step
    rng = stream(base, 56002)
    z = rng.uniform(-1., 1., (len(params), TRAIN+VALID, 5))*[np.pi, np.pi, 10., 10., 5.]
    nxt = step(params[:, None], lengths[:, None], z[..., :4], z[..., 4])
    na, nb = rng.normal(size=(2, *nxt.shape))*np.array([.002, .002, .02, .02])
    for scale in (1/20, 1.):
        x = z.copy()
        x[..., :4] += scale*na
        y = (nxt[..., 2:]+scale*nb[..., 2:]-x[..., 2:4])/DT
        yield (x[:, :TRAIN], y[:, :TRAIN]), (x[:, TRAIN:], y[:, TRAIN:])


def _test(params, lengths, bank, base, guard):
    from pend_discover import DT, step
    rng = stream(base, 56003)
    n = len(params)
    z = rng.uniform(-1., 1., (n, 96, 5))*[np.pi, np.pi, 15., 15., 5.]
    z[..., 2:4] = np.sign(z[..., 2:4])*(10.+abs(z[..., 2:4])/3)
    still, free = z.copy(), z.copy()
    still[..., 2:] = 0.
    free[..., 4] = 0.
    rows = {k: {} for k in GROUPS['056']}
    def actual(a):
        nxt = step(params[:, None], lengths[:, None], a[..., :4], a[..., 4])
        return (nxt[..., 2:]-a[..., 2:4])/DT

    truth = {k: actual(a) for k, a in [('forecast', z), ('free', free), ('gravity', still)]}
    truth['velocity'] = truth['free']-truth['gravity']
    truth['motor'] = truth['forecast']-truth['free']
    targets = [_reference(p, l) for p, l in zip(params, lengths)]
    # Verify the numerical projection away from the interpolation points.
    np.testing.assert_allclose(np.array([m(x) for m, x in zip(targets, z)]),
                               truth['forecast'], rtol=1.e-8, atol=1.e-7)
    origin = rng.uniform(-1., 1., (n, 12, 4))*[np.pi, np.pi, 3., 3.]
    impulses = rng.uniform(-5., 5., (12, n, 12))
    end = origin
    for u in impulses:
        end = step(params[:, None], lengths[:, None], end, u)
    for name, laws in bank.items():
        guard()
        pred = {k: np.array([m(x) for m, x in zip(laws, a)])
                for k, a in [('forecast', z), ('free', free), ('gravity', still)]}
        pred['velocity'] = pred['free']-pred['gravity']
        pred['motor'] = pred['forecast']-pred['free']
        for key in ('forecast', 'gravity', 'velocity', 'motor'):
            err = (pred[key]-truth[key])**2
            ok = (err.mean(1) <= .001**2*np.square(truth[key]).mean(1)).all(1)
            rows[key][name] = _count(ok)
            if key in ('forecast', 'velocity'):
                tight = (err.mean(1) <= .0001**2*np.square(truth[key]).mean(1)).all(1)
                rows['precise' if key == 'forecast' else 'fast_precise'][name] = _count(tight)
            if key == 'forecast':
                rows['standard'][name] = _count(ok[:n//2])
                rows['shifted'][name] = _count(ok[n//2:])
        rows['support'][name] = _count([np.array_equal(m.weights != 0., t.weights != 0.)
                                        for m, t in zip(laws, targets)])
        rows['denominator'][name] = _count([m.index == t.index and abs(m.factor-t.factor) <= .001
                                            for m, t in zip(laws, targets)])
        state = origin.copy()
        valid = np.ones(state.shape[:2], bool)
        for u in impulses:
            inp = np.concatenate((state, u[..., None]), axis=-1)
            acc = np.array([m(x) for m, x in zip(laws, inp)])
            state[..., 2:] += DT*acc
            state[..., :2] += DT*state[..., 2:]
            valid &= abs(state).max(-1) < 1000
            state[~valid] = 0.
        error = abs(state[..., :2]-end[..., :2]).max(2)
        rows['rollout'][name] = _count(valid & (error <= .002))
        rows['rollout_precise'][name] = _count(valid & (error <= .0002))
    return rows


def run(study, base, n, rank, guard, trace=None):
    from pend_discover import LENGTHS, draw
    if study != '056' or type(n) is not int or n < 16 or n % 16:
        raise ValueError('Expected 056 and a multiple of 16')
    guard()
    params = draw(base, n)
    factors = stream(base, 56001).uniform(.15, .30, (n, 2))
    lengths = LENGTHS*(1.+factors*np.repeat([0., 0., -1., 1.], n//4)[:, None])
    fine, noisy = _sample(base, params, lengths)
    sparse, controls = _discover(*fine, rank)
    guard()
    dense, direct = map(list, zip(*controls))
    bank = dict(sparse=sparse, dense=dense, direct=direct, noisy=fit(*noisy, rank))
    guard()
    totals = _test(params, lengths, bank, base, guard)
    if trace is not None:
        trace.update(lengths=lengths.tolist(), learned=[m.export() for m in sparse])
    return totals, dict(study=study, train=TRAIN, valid=VALID, frequencies=FREQ.tolist(),
                        selected=sparse[0].export())
