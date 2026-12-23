"""034. Can a directional probe recover a distinction invisible at rest?"""
from itertools import product

import numpy as np

import batch_arm as arm
from glide_experiment import _count
from glide_scene import stream


STUDIES = ('034',)
# Same torque magnitude, squared effort and duration. Mirrored probes are redundant.
PROBES = np.repeat([[2.5, *tail] for tail in product((-2.5, 2.5), repeat=5)], 6, axis=1)
SENSOR = np.array([.014, .12])
METHODS = ('direction', 'average', 'motion', 'uniform')
GROUPS = {'034': dict(identify=METHODS+('blind',), load=METHODS+('blind',),
                      drag=METHODS+('blind',), forecast=METHODS+('midpoint', 'blind'),
                      large=METHODS+('midpoint', 'blind'),
                      distinction=('exchange',), bound=('midpoint_identity',))}


def comparisons(study):
    return 2*len(METHODS)


def _cases(base, n):
    """Each task has a familiar pair for each of two possible uncertainties."""
    rng = stream(base, 8200)
    mass = rng.uniform(.30, .95, (n, 1))
    drag = rng.uniform(.09, .23, (n, 1))
    dm = rng.uniform(.025, .095, (n, 1))
    db = rng.uniform(.018, .064, (n, 1))
    coeff = arm.coefficients(mass+dm*[-1, 1, 0, 0], drag+db*[0, 0, -1, 1])
    # The agent receives a pair index, never the hidden sign.
    axis = rng.permutation(n) % 2
    hidden = rng.integers(2, size=n)
    return coeff, axis, hidden


def policy(bank, axis, random_index):
    """Past noisy fits only. Compare a specified difference with two global scores."""
    end = arm.simulate(bank[:, :, None], PROBES, np.zeros(2))[:, :, :, -1] / SENSOR
    delta = end[:, 1::2]-end[:, ::2]
    gram = np.einsum('ndpa,nepa->npde', delta, delta)
    scores = gram.diagonal(axis1=2, axis2=3)
    directional = scores.transpose(0, 2, 1)[np.arange(len(bank)), axis]
    methods = dict(direction=directional.argmax(1), average=gram.trace(axis1=2, axis2=3).argmax(1),
                   motion=np.square(end.mean(1)).sum(2).argmax(1), uniform=random_index)
    return methods, end, gram


def run(study, base, n, rank, guard, trace=None):
    if study not in STUDIES:
        raise ValueError('Expected 034')
    guard()
    coeff, axis, hidden = _cases(base, n)
    obs, u = arm.probe(coeff, base, 8201)
    bank = arm.fit(obs, u)
    rng = stream(base, 8202)
    rows = np.arange(n)
    options = axis[:, None]*2+np.arange(2)
    selected = options[rows, hidden]
    picks, end, gram = policy(bank, axis, rng.integers(len(PROBES), size=n))
    # Paired sensor noise. Every policy can see one intervention of equal duration.
    noise = rng.normal(size=(n, 2))
    predicted = {}
    for method, chosen in picks.items():
        guard()
        observed = arm.simulate(coeff[rows, selected], PROBES[chosen], np.zeros(2))[:, -1]
        candidate = end[rows[:, None], options, chosen[:, None]]
        predicted[method] = rank(candidate, observed/SENSOR+noise).argmin(1)
    predicted['blind'] = np.zeros(n, int)
    totals = {}
    for name, mask in [('identify', np.ones(n, bool)), ('load', axis == 0), ('drag', axis == 1)]:
        totals[name] = {a: _count((b == hidden)[mask]) for a, b in predicted.items()}

    # Held-out continuations are sampled independently of the selector.
    future = np.repeat(rng.uniform(-3.5, 3.5, (n, 1, 32, 4)), arm.DUR, axis=-1)
    def continuation(models):
        return arm.simulate(models[rows[:, None], options][:, :, None], future,
                            np.zeros(2))[:, :, :, -1, 0]
    answers = continuation(coeff)
    fit = continuation(bank)
    actual = answers[rows, hidden]
    estimates = {a: fit[rows, j] for a, j in predicted.items()}
    estimates['midpoint'] = fit.mean(1)
    for name, limit in [('forecast', .025), ('large', .10)]:
        totals[name] = {a: _count(abs(f-actual) <= limit if name == 'forecast'
                                  else abs(f-actual) > limit) for a, f in estimates.items()}

    # A structural witness. The fitted midpoint lacks the hidden sign.
    mid = estimates['midpoint']
    mse = ((mid[:, None]-answers)**2).mean(1)
    lower = ((answers[:, 0]-answers[:, 1])/2)**2
    rhs = (mid-answers.mean(1))**2 + lower
    totals['bound'] = dict(midpoint_identity=_count(np.isclose(mse, rhs, atol=1e-12, rtol=0)))
    # Check whether the two individually optimal probes reverse their ranking
    # along the two axes. This is sufficient for an indefinite Gram difference.
    a = gram[rows, gram[:, :, 0, 0].argmax(1)]
    b = gram[rows, gram[:, :, 1, 1].argmax(1)]
    totals['distinction'] = dict(exchange=_count(
        (a[:, 0, 0]-b[:, 0, 0] > 1e-8) & (b[:, 1, 1]-a[:, 1, 1] > 1e-8)))
    if trace is not None:
        trace.update(picks={k: v.tolist() for k, v in picks.items()}, axis=axis.tolist(),
                     hidden=hidden.tolist(), floor=lower.mean(1).tolist())
    model = dict(format='directional-v1', estimates=bank[0].tolist(), sensor=SENSOR.tolist(),
                 probe_ticks=6, axis=int(axis[0]), probe=PROBES[picks['direction'][0], ::6].tolist())
    return totals, model
