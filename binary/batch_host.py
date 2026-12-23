"""031. Does learned arm physics help the same frozen JEPA on unseen loads?"""
import numpy as np

import batch_arm as arm
from glide_scene import stream
from glide_experiment import _count
from inquiry_jepa import JEPA, train


STUDIES = ('031',)
ARMS = ('residual', 'attached', 'spectral', 'plain', 'wrong', 'linear', 'physics', 'nonneural')
GROUPS = {'031': {k: ARMS for k in ('endpoint', 'tight', 'choose', 'regret',
                                    'ordinary', 'extreme', 'extreme_tight')}}
TRAIN, STEPS = 256, 24
BRANCH = np.repeat(np.array([[1, 0, 0, 0], [1, 1, 0, -1], [1, 1, 1, -1],
                             [.5, 0, 1, .5]])*3.5, 7, axis=1)


def comparisons(study):
    return 4*len(ARMS)


def _render(states):
    """Encode noisy position and rate as a point on a 16 by 16 sensor plane."""
    x = ((states[..., 0]+.6)*4.4)[..., None, None]
    y = (7.5+states[..., 1]*.9)[..., None, None]
    v, u = np.mgrid[:16, :16]
    return np.exp(-((x-u)**2+(y-v)**2)/1.4).astype(np.float32).reshape(len(states), 4, 256)


def _panel(base, n, part, training):
    rng = stream(base, part)
    mass = rng.uniform(.30, 1., n)
    if not training:
        mass[n//2:] = np.where(rng.random(n//2) > .5, rng.uniform(.05, .22, n//2),
                               rng.uniform(1.08, 1.25, n//2))
    coeff = arm.coefficients(mass, rng.uniform(.02, .30, n))
    obs, cmd = arm.probe(coeff, base, part)
    end = arm.simulate(coeff[:, None], BRANCH, np.zeros(2))[:, :, -1]
    if training:
        end += stream(base, part+10).normal(size=end.shape)*arm.NOISE
    return obs, cmd, end


def _history(obs):
    return _render(obs[:, [8, 16, 24, 32]])


def train_host(base, obs, outcomes, spectral, guard, steps=STEPS):
    """Identical initial parameters, minibatches and EMA targets in both arms."""
    x, y = _history(obs), _render(outcomes)
    rng = stream(base, 8113)
    host = JEPA(int(stream(base, 8114).integers(2**32)))
    for j in range(steps):
        guard()
        ids = rng.choice(len(x), train.BATCH, replace=False)
        kernel = None
        if spectral:
            angle = outcomes[ids, :, 0]
            table = np.where(angle > np.median(angle, axis=0), 1, -1)
            kernel = train.response_kernel(table, 'spectral')
        loss, aux, grad = host.loss_grad(x[ids], host.targets(y[ids]), kernel, train.STRENGTH)
        if not np.isfinite(loss+aux):
            raise FloatingPointError('Nonfinite JEPA loss')
        host.update(grad, train.LR, train.EMA)
    return host


def _latent(host, obs):
    z, _ = host.encode(_history(obs))
    pred, _ = host.predict(z)
    return pred.transpose(1, 0, 2).astype(float)


def features(plain, spectral, obs, commands):
    """No simulator parameters or future outcomes are passed into this function."""
    raw = obs[:, 1:].reshape(len(obs), -1)
    raw = np.broadcast_to(raw, (4, *raw.shape))
    p = np.concatenate((raw, _latent(plain, obs)), axis=2)
    s = np.concatenate((raw, _latent(spectral, obs)), axis=2)
    coeff = arm.fit(obs, commands)
    physics = arm.simulate(coeff[:, None], BRANCH, np.zeros(2))[:, :, -1, 0]
    value = physics.T[..., None]
    return dict(residual=s, attached=np.concatenate((s, value), axis=2), spectral=s, plain=p,
                wrong=np.concatenate((s, np.roll(value, 1, axis=1)), axis=2),
                linear=raw, physics=physics, nonneural=np.concatenate((raw, value), axis=2))


def fit_heads(x, labels):
    """Separate ridge regressions per intervention. Use only development-arm labels."""
    heads = {}
    for name, a in x.items():
        if name == 'physics':
            continue
        center = a.mean(1, keepdims=True)
        scale = np.maximum(a.std(1, keepdims=True), .01)
        b = (a-center)/scale
        bt = b.transpose(0, 2, 1)
        y = (labels-x['physics'] if name == 'residual' else labels).T[..., None]
        mean = y.mean(1, keepdims=True)
        w = np.linalg.solve(bt @ b + 1.0*np.eye(b.shape[2]), bt @ (y-mean))/scale.transpose(0, 2, 1)
        heads[name] = w, mean-center @ w
    return heads


def predict(heads, views):
    out = dict(physics=views['physics'])
    for k, (w, b) in heads.items():
        out[k] = (views[k] @ w + b)[:, :, 0].T
    out['residual'] += out['physics']
    return out


def rebuild(base, guard=lambda: None, steps=STEPS):
    obs, cmd, y = _panel(base, TRAIN, 8100, True)
    hosts = [train_host(base, obs, y, flag, guard, steps) for flag in (False, True)]
    return hosts[0], hosts[1], fit_heads(features(*hosts, obs, cmd), y[:, :, 0])


def run(study, base, n, rank, guard, trace=None):
    if study not in STUDIES:
        raise ValueError('Expected 031')
    plain, spectral, heads = rebuild(base, guard)
    guard()
    obs, cmd, end = _panel(base, n, 8101, False)
    pred = predict(heads, features(plain, spectral, obs, cmd))
    targets = stream(base, 8112).uniform(.17, 1.05, n)
    truth = end[:, :, 0]
    distance = abs(truth-targets[:, None])
    totals = {k: {} for k in GROUPS[study]}
    choices = {}
    for name in ARMS:
        err = abs(pred[name]-truth)
        totals['endpoint'][name] = _count(err <= .025)
        totals['tight'][name] = _count(err <= .005)
        totals['ordinary'][name] = _count(err[:n//2] <= .025)
        totals['extreme'][name] = _count(err[n//2:] <= .025)
        totals['extreme_tight'][name] = _count(err[n//2:] <= .005)
        j = rank(pred[name][..., None], targets[:, None]).argmin(1)
        choices[name] = j
        totals['choose'][name] = _count(j == distance.argmin(1))
        totals['regret'][name] = _count(distance[np.arange(n), j]-distance.min(1) <= .01)
    if trace is not None:
        trace.update(target=targets.tolist(), truth=truth.tolist(),
                     forecasts={k: x.tolist() for k, x in pred.items()},
                     choices={k: x.tolist() for k, x in choices.items()})
    # Model weights are reproduced from the training recipe. Never serialize the test labels.
    model = dict(format='arm-host-recipe-v1', base=base, train=TRAIN, steps=STEPS,
                 weights=int(sum(x.size for x in spectral.params.values())),
                 seed=int(stream(base, 8114).integers(2**32)),
                 branches=BRANCH[:, ::7].tolist(),
                 physics_gain=heads['attached'][0][:, -1, 0].tolist())
    return totals, model
