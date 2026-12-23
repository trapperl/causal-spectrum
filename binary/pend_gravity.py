"""052 supplement. Can gravity be read from a locally fitted transition?

Keep the data-only transition fit, the labeled calibration readout, the
mechanical interpretation and simulator scoring separate.
"""
import numpy as np

from glide_experiment import _count
from glide_scene import stream
import pend_discover as local


READOUTS = ('mechanical', 'calibrated', 'permuted', 'fixed')
GROUPS = {'052': dict(local.GROUPS['052'])}
GROUPS['052'].update(dict.fromkeys(('gravity_reference', 'gravity_shift', 'gravity_low',
                                   'gravity_high', 'gravity_tight', 'gravity_short'), READOUTS))
GROUPS['052']['gravity_ratio'] = ('response', 'mechanical', 'calibrated', 'fixed')
GROUPS['052']['ratio_tight'] = GROUPS['052']['gravity_ratio']
comparisons = local.comparisons
RESETS, TRAIN = 256, 128


def observations(params, acceleration, rng):
    """Evaluator only. Generate independent probes, with no gravity channel."""
    n = len(params)
    z = rng.uniform(-1., 1., (n, RESETS, 4))*[.075, .075, .8, .8]
    commands = rng.uniform(-2., 2., (n, RESETS, 4))
    states = [z]
    for u in commands.transpose(2, 0, 1):
        z = local.step(params[:, None], local.LENGTHS, z, u, gravity=acceleration[:, None])
        states.append(z)
    path = np.stack(states, axis=2)
    return path+rng.normal(size=path.shape)*local.ctrl.NOISE, commands


def response(m):
    """Change of rate with angle in the local transition."""
    return np.linalg.norm(m[:, 2:, :2], axis=(1, 2))


def ratio(new, old):
    return np.divide(new, old, out=np.zeros_like(new), where=np.abs(old) > 1e-10)


def mechanical(m):
    """Interpret the transition using known sensor conventions and rod specs.

    B is the motor column at the two rate outputs. The angle columns H
    satisfy H_q - H_r = B G1 and H_vr = (B_v + B_w) G2 by symmetry of
    the inverse inertia. The unknown payload cancels in G1/L1 - G2/L2.
    """
    b = m[:, 2:, 4]
    h = m[:, 2:, :2]
    g1 = ratio((b*(h[:, :, 0]-h[:, :, 1])).sum(1), (b*b).sum(1))
    g2 = ratio(h[:, 0, 1], b.sum(1))
    return (g1/.4-g2/.3)/.825


def calibrate(m, labels):
    """Ridge readout of all 20 coefficients, trained on separate labeled worlds."""
    x = m.reshape(len(m), -1)
    mean, y = x.mean(0), labels.mean()
    scale = np.maximum(x.std(0), .0001)
    z = (x-mean)/scale
    w = np.linalg.solve(z.T@z + np.eye(x.shape[1]), z.T@(labels-y))/scale
    return w, y-mean@w


def predict(m, readout, permutation):
    w, c = readout
    g = mechanical(m)
    return dict(mechanical=g, calibrated=m.reshape(len(m), -1)@w+c,
                permuted=g[permutation], fixed=np.full(len(m), 9.81))


def experiment(base, n, guard, trace=None):
    rng = stream(base, 52400)
    def params(count):
        return rng.uniform([.05, .10, .04], [.85, .46, .16], (count, 3))
    train_g = rng.uniform(6., 11., TRAIN)
    training = observations(params(TRAIN), train_g, stream(base, 52401))
    readout = calibrate(local.fit_transition(*training), train_g)
    guard()
    bodies = params(n)
    old_g = rng.uniform(6., 11., n)
    low = rng.permutation(n) < n//2
    new_g = np.where(low, rng.uniform(3., 5., n), rng.uniform(12., 14., n))
    order = rng.permutation(n)
    old = local.fit_transition(*observations(bodies, old_g, stream(base, 52402)))
    guard()
    test = observations(bodies, new_g, stream(base, 52403))
    new = local.fit_transition(*test)
    train_short = local.fit_transition(*(x[:, :16] for x in training))
    short = local.fit_transition(*(x[:, :16] for x in test))
    short_est = predict(short, calibrate(train_short, train_g), order)
    old_est, new_est = [predict(m, readout, order) for m in (old, new)]
    ratios = dict(response=ratio(response(new), response(old)))
    for k in ('mechanical', 'calibrated', 'fixed'):
        ratios[k] = ratio(new_est[k], old_est[k])
    def score(est, truth, mask=slice(None), tolerance=.10):
        return {name: _count((abs(value-truth) <= tolerance*truth)[mask]) for name, value in est.items()}
    totals = dict(gravity_reference=score(old_est, old_g), gravity_shift=score(new_est, new_g),
                  gravity_low=score(new_est, new_g, low), gravity_high=score(new_est, new_g, ~low),
                  gravity_tight=score(new_est, new_g, tolerance=.02),
                  gravity_short=score(short_est, new_g), gravity_ratio=score(ratios, new_g/old_g),
                  ratio_tight=score(ratios, new_g/old_g, tolerance=.02))
    if trace is not None:
        trace.update(reference=old_g.tolist(), test=new_g.tolist(),
                     original=old.tolist(), shifted=new.tolist(),
                     absolute={k: v.tolist() for k, v in new_est.items()},
                     relative={k: v.tolist() for k, v in ratios.items()})
    model = dict(slope=readout[0].tolist(), intercept=float(readout[1]),
                 reference=old[0].tolist(), shifted=new[0].tolist())
    return totals, model


def run(study, base, n, rank, guard, trace=None):
    if study != '052':
        raise ValueError('Gravity panel belongs to study 052')
    totals, model = local.run(study, base, n, rank, guard, trace=trace)
    extra, model['gravity'] = experiment(base, n, guard, None if trace is None else
                                         trace.setdefault('gravity', {}))
    totals.update(extra)
    return totals, model
