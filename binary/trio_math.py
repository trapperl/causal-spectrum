"""035–037. Infer decay, certify nonlinear laws, then seek a counterexample."""
from itertools import product

import numpy as np

from glide_experiment import _count
from glide_scene import stream


DECAY = ('learned', 'constant', 'axis', 'determinant')
WARP = ('quartic', 'small', 'quadratic')
STOP = ('energy', 'motion', 'uniform', 'passive')
GROUPS = {
    '035': dict.fromkeys(('transfer', 'rate', 'shape', 'joint'), DECAY),
    '036': dict.fromkeys(('proved', 'rate', 'reject', 'joint'), WARP),
    '037': dict.fromkeys(('detect', 'retain', 'joint', 'expose'), STOP)
}
STUDIES = tuple(GROUPS)
RATES = np.arange(390, 501)/500.
DEN = 12
SCALE = DEN**2
GRID = np.arange(104, 143)
POWERS = tuple((j-k, k) for j in (2, 3, 4) for k in range(j+1))
DIRECTIONS = 24


def comparisons(study):
    return {'035': 2*len(RATES), '036': 2*(len(GRID)+64), '037': 2*DIRECTIONS}[study]


def _counts(arms, values):
    return {key: _count(values[:, j]) for j, key in enumerate(arms)}


def _basis(x):
    u, v = np.moveaxis(x, -1, 0)
    return np.stack([u*u, u*v, v*v, u, v], axis=-1)


def _fit_rate(x, y, val, target, rates, rank, center=False):
    """Least-varying direction for each multiplier. Hold out selection pairs."""
    if center:
        x, y, val, target = [u-u.mean(1, keepdims=True) for u in (x, y, val, target)]
    xx, yy, xy = [u.swapaxes(1, 2) @ v for u, v in ((x, x), (y, y), (x, y))]
    r = rates[None, :, None, None]
    gram = yy[:, None]-r*(xy + xy.swapaxes(1, 2))[:, None]+r*r*xx[:, None]
    coeff = np.linalg.eigh(gram)[1][..., 0]
    coeff /= np.take_along_axis(coeff, abs(coeff).argmax(2)[..., None], 2)
    scores = _cost(coeff, val, target, rates[None, :], rank)
    pick = scores.argmin(1)
    return rates[pick], coeff[np.arange(len(x)), pick], coeff[:, -1]


def _cost(coeff, val, target, r, rank):
    ref, future = [coeff @ a.swapaxes(1, 2) for a in (val, target)]
    rms = np.sqrt(np.mean(ref**2, axis=2, keepdims=True))
    err = (future-r[..., None]*ref)/np.maximum(rms, 1e-12)
    err = np.where(rms > 1e-9, np.clip(16*err, -100., 100.), 100.)
    return rank(err, np.zeros((len(val), val.shape[1])))


def _linear(base, n):
    rng = stream(base, 35001)
    r = rng.uniform(.80, .99, n)
    theta = rng.uniform(.55, 1.35, n)
    stretch = rng.uniform(1.1, 2., n)
    c, s = np.cos(theta)*np.sqrt(r), np.sin(theta)*np.sqrt(r)
    m = np.stack((c, -stretch*s, s/stretch, c), axis=1).reshape(n, 2, 2)
    phi = rng.uniform(0., np.pi, n)
    a, b = np.cos(phi), np.sin(phi)
    rot = np.stack((a, -b, b, a), axis=1).reshape(n, 2, 2)
    return rot @ m @ rot.swapaxes(1, 2)


def _area(m, center):
    """Expand det(z-c, L(z-c)), omitting the constant."""
    a, b, d = m[:, 1, 0], m[:, 1, 1]-m[:, 0, 0], -m[:, 0, 1]
    u, v = center.T
    return np.column_stack((a, b, d, -2*a*u-b*v, -2*d*v-b*u))


def _affine(x, m, c):
    return (x-c[:, None]) @ m.swapaxes(1, 2)+c[:, None]


def _shifted(base, n, rank, guard):
    m = _linear(base, n)
    c = stream(base, 35002).uniform(-.5, .5, (n, 2))
    pairs = []
    for split in (35003, 35004):
        rng = stream(base, split)
        x = rng.uniform(-1., 1., (n, 80, 2))
        y = _affine(x, m, c)
        pairs.extend([p+rng.normal(0., .004, x.shape) for p in (x, y)])
    design = [_basis(a) for a in pairs]
    r, w, fixed = _fit_rate(*design, RATES, rank, center=True)
    cols = [0, 2, 3, 4]
    r0, w0, _ = _fit_rate(*(a[:, :, cols] for a in design), RATES, rank, center=True)
    axis = np.zeros_like(w)
    axis[:, cols] = w0
    x, y = pairs[:2]
    a = np.concatenate([x, np.ones((*x.shape[:-1], 1))], axis=2)
    at = a.swapaxes(1, 2)
    fitted = np.linalg.solve(at @ a, at @ y).swapaxes(1, 2)
    L = fitted[:, :, :2]
    center = np.linalg.solve(np.eye(2)-L, fitted[:, :, 2:])[..., 0]
    weights = np.stack([w, fixed, axis, _area(L, center)], axis=1)
    rates = np.stack([r, np.ones(n), r0, np.linalg.det(L)], axis=1)
    guard()
    state = stream(base, 35005).uniform(-1., 1., (n, 16, 2))
    def contrast(z):
        h = weights @ _basis(z).swapaxes(1, 2)
        return h-h.mean(2, keepdims=True)
    init = contrast(state)
    errs = []
    for j in range(1, 25):
        state = _affine(state, m, c)
        errs.append(contrast(state)-init*(rates**j)[:, :, None])
    transfer = np.mean(np.square(errs), axis=(0, 3)) <= .03**2*np.mean(init**2, 2)
    good_rate = abs(rates-np.linalg.det(m)[:, None]) <= .005
    exact = _area(m, c)
    shape = abs((weights*exact[:, None]).sum(2)) >= .995*(
        np.linalg.norm(weights, axis=2)*np.linalg.norm(exact, axis=1)[:, None])
    rows = dict(transfer=transfer, rate=good_rate, shape=shape, joint=transfer & good_rate & shape)
    return ({g: _counts(DECAY, v) for g, v in rows.items()},
            dict(format='shifted', rate=float(r[0]), weights=w[0].tolist()))


# Hidden linear coordinates (u,v) appear as x=u, y=v-k*u²/2.
MAPS = np.array([(p, q, s, t) for p, q, s, t in
                 product(range(8, 12), range(-7, -2), range(3, 8), range(8, 12))
                 if GRID[0] <= p*t-q*s <= GRID[-1]], dtype=int)


def _warps(base, n):
    rng = stream(base, 36001)
    return np.column_stack((MAPS[rng.integers(len(MAPS), size=n)],
                            rng.choice([-2, -1, 1, 2], size=n)))


def _warp_pairs(base, part, maps, size, noise):
    rng = stream(base, part)
    u = rng.uniform(-1., 1., (len(maps), size, 2))
    v = u @ maps[:, :4].reshape(-1, 2, 2).swapaxes(1, 2)/DEN
    for z in (u, v):
        z[..., 1] -= .5*maps[:, 4:]*z[..., 0]**2
        z += rng.normal(0., noise, z.shape)
    return u, v


def _poly(points):
    x, y = points[..., 0], points[..., 1]
    return np.stack([x**a*y**b for a, b in POWERS], axis=-1)


def _propose(pairs, rank, degree):
    x, y, val, target = [z[:, :, :degree] for z in pairs]
    rate, w, _ = _fit_rate(x, y, val, target, GRID/SCALE, rank)
    guesses = np.rint(w[:, None]*np.arange(1, 65)[None, :, None]).astype(int)
    scores = _cost(guesses, val, target, rate[:, None], rank)
    ids = np.arange(len(x))
    return (np.rint(rate*SCALE).astype(int), guesses[ids, scores.argmin(1)],
            guesses[ids, scores[:, :8].argmin(1)])


def _scaled(w, u, v, k, d):
    # d divides DEN. x=u/d, y=v/d-k*x*x/2. Clear a common denominator.
    scale = 2*SCALE
    x, y = u*(scale//d), v*(scale//d)-k*u*u*(SCALE//(d*d))
    return sum(c*x**a*y**b*scale**(4-a-b) for c, (a, b) in zip(w, POWERS) if c)


def certified(matrix, rate, w):
    """Check the full polynomial by interpolation in the hidden coordinates."""
    if (len(matrix) != 5 or len(w) not in (3, 12) or not any(w)
            or any(type(x) is not int for x in [*matrix, rate, *w])):
        raise ValueError('Invalid rational map or coefficient list')
    p, q, s, t, k = matrix
    for u, v in product(range(-4, 5), repeat=2):
        source = _scaled(w, u, v, k, 1)
        after = _scaled(w, p*u+q*v, s*u+t*v, k, DEN)
        if SCALE*after != rate*source:
            return False
    return True


def _proof_counts(base, proofs):
    if not isinstance(proofs, list) or not proofs:
        raise ValueError('Missing proofs')
    maps = _warps(base, len(proofs)).tolist()
    out = {g: [] for g in GROUPS['036']}
    for m, row in zip(maps, proofs):
        if (not isinstance(row, list) or len(row) != 29 or any(type(x) is not int for x in row)
                or row[0] not in GRID or row[25] not in GRID
                or max(map(abs, row[1:13])) > 64 or max(map(abs, row[13:25])) > 8
                or max(map(abs, row[26:])) > 64):
            raise ValueError('Invalid proposal row')
        p, q, s, t, _ = m
        rates = [row[0], row[0], row[25]]
        coeffs = [row[1:13], row[13:25], row[26:]]
        proved = [certified(m, r, w) for r, w in zip(rates, coeffs)]
        reject = [not certified(m, r+1, w) for r, w in zip(rates, coeffs)]
        out['proved'].append(proved)
        out['rate'].append([r == p*t-q*s for r in rates])
        out['reject'].append(reject)
        out['joint'].append([a and b for a, b in zip(proved, reject)])
    return {g: _counts(WARP, np.array(v)) for g, v in out.items()}


def verify_proofs(base, proofs, totals):
    if _proof_counts(base, proofs) != totals:
        raise ValueError('Published counts disagree with exact rechecks')
    return True


def _quartic(base, n, rank, guard):
    maps = _warps(base, n)
    train = _warp_pairs(base, 36002, maps, 128, .0001)
    valid = _warp_pairs(base, 36003, maps, 64, 0.)
    pairs = [_poly(z) for z in (*train, *valid)]
    guard()
    rate, main, small = _propose(pairs, rank, 12)
    guard()
    other_rate, quad, _ = _propose(pairs, rank, 3)
    rows = np.column_stack([rate, main, small, other_rate, quad]).tolist()
    totals = _proof_counts(base, rows)
    return totals, dict(format='warped', base=base, proofs=rows, totals=totals)


def _challenge(m_fit, base, rank):
    n = len(m_fit)
    v = _area(m_fit, np.zeros((n, 2)))[:, :3]
    v *= 2./(v[:, :1]+v[:, 2:])
    r = np.linalg.det(m_fit)
    angles = np.arange(DIRECTIONS)*np.pi/DIRECTIONS
    dirs = .72*np.stack([np.cos(angles), np.sin(angles)], axis=1)
    dirs = np.broadcast_to(dirs, (n, DIRECTIONS, 2))
    energy = (_basis(dirs)[..., :3]*v[:, None]).sum(-1)
    energy_score = rank(energy[..., None], np.zeros((n, 1)))
    path = []
    x = dirs
    for _ in range(8):
        x = x @ m_fit.swapaxes(1, 2)
        path.append(x)
    motion = rank(np.concatenate(path, axis=2), np.zeros((n, 16)))
    rand = stream(base, 37004).integers(DIRECTIONS, size=n)
    cols = np.stack([energy_score.argmax(1), motion.argmax(1), rand, rand], axis=1)
    states = dirs[np.arange(n)[:, None], cols]
    states[:, -1] *= .2
    return states, r, v


def _trials(states, m, stop, r, v, noise):
    x = states
    exposed = np.zeros(x.shape[:2], bool)
    def h(z):
        return (_basis(z)[..., :3]*v[:, None]).sum(2)
    init = h(x+noise[0])
    error = []
    for j in range(1, 9):
        x = x @ m.swapaxes(1, 2)
        if stop is not None:
            extent = (x*stop[:, None]).sum(2)
            excess = extent-np.clip(extent, -.80, .80)
            x -= excess[:, :, None]*stop[:, None]
            exposed |= excess != 0.
        error.append(abs(h(x+noise[j])-init*r[:, None]**j))
    return np.max(error, axis=0)/np.maximum(1.e-8, abs(init)), exposed


def _breakdown(base, n, rank, guard):
    m = _linear(base, n)
    rng = stream(base, 37001)
    x = rng.uniform(-.18, .18, (n, 64, 2))
    y = x @ m.swapaxes(1, 2)
    x += rng.normal(0., .0005, x.shape)
    y += rng.normal(0., .0005, y.shape)
    xt = x.swapaxes(1, 2)
    m_fit = np.linalg.solve(xt @ x, xt @ y).swapaxes(1, 2)
    states, r, v = _challenge(m_fit, base, rank)
    guard()
    phi = stream(base, 37002).uniform(0., np.pi, n)
    stop = np.stack([np.cos(phi), np.sin(phi)], axis=1)
    noise = stream(base, 37003).normal(0., .0005, (9, n, 1, 2))
    ordinary, _ = _trials(states, m, None, r, v, noise)
    changed, exposed = _trials(states, m, stop, r, v, noise)
    detect = changed > .05
    retain = ordinary <= .05
    rows = dict(detect=detect, retain=retain, joint=detect & retain, expose=exposed)
    return ({g: _counts(STOP, value) for g, value in rows.items()},
            dict(format='breakdown', rate=float(r[0]), weights=v[0].tolist(),
                 start=states[0, 0].tolist(), fitted=m_fit[0].tolist()))


def verify_model(study, model):
    """Check numerical-export schema or certify every exact proposal in the export."""
    if study not in STUDIES or not isinstance(model, dict):
        raise ValueError('Invalid math study or export')
    if study == '036':
        if model.get('format') != 'warped' or type(model.get('base')) is not int:
            raise ValueError('Expected warped identities')
        return verify_proofs(model['base'], model.get('proofs'), model.get('totals'))
    fmt = 'shifted' if study == '035' else 'breakdown'
    dims = dict(weights=(5,), rate=()) if study == '035' else dict(
        weights=(3,), rate=(), start=(2,), fitted=(2, 2))
    if model.get('format') != fmt:
        raise ValueError('Invalid model family')
    for k, size in dims.items():
        a = np.asarray(model.get(k))
        if a.shape != size or a.dtype.kind not in 'ifu' or not np.isfinite(a).all():
            raise ValueError('Invalid model field')
    if not 0 < model['rate'] <= 1 or not any(model['weights']):
        raise ValueError('Invalid multiplier or polynomial')
    if study == '037':
        m = np.asarray(model['fitted'])[None]
        w = _area(m, np.zeros((1, 2)))[0, :3]
        if (abs(float(np.linalg.det(m[0]))-model['rate']) > 1e-8 or
                not np.allclose(2*w/(w[0]+w[2]), model['weights'], atol=1e-8, rtol=0)):
            raise ValueError('Inconsistent learned determinant')
    return True


def run(study, base, n, rank, guard, trace=None):
    if study not in STUDIES or n <= 0:
        raise ValueError('Invalid math study or task count')
    guard()
    fn = {'035': _shifted, '036': _quartic, '037': _breakdown}[study]
    totals, model = fn(base, n, rank, guard)
    if trace is not None:
        trace['first'] = model
    guard()
    return totals, model
