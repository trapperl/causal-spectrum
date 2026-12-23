"""061. Carry fitted length powers across loads, recalibrating only the amplitudes."""
from itertools import combinations

import numpy as np

from free_control import DOWN, SENSOR, acceleration
from free_fit import Law, SIZE
import free_plan as planner
from glide_experiment import _count
from glide_scene import stream
from living_control import TOTAL, attempt, score
from scaling_control import SPLITS, solutions
import scaling_data as data
import scaling_fit


SLOTS, DONORS = 16, 3
METHODS = ('carry2', 'fresh2', 'near2', 'carry0', 'carry1', 'near1',
           'carry4', 'fresh4', 'near4', 'full17', 'stale', 'oracle')
GROUPS = {'061': {
    **dict.fromkeys(('settle', *SPLITS, 'forecast', 'overspeed', 'feasible'), METHODS),
    'outside1': ('carry1', 'near1', 'full17'),
    'outside4': ('carry4', 'fresh4', 'near4', 'full17'),
    'source_speed': ('explore',),
}}


def comparisons(study):
    return len(METHODS)*data.TARGET*TOTAL*len(planner.TORQUES)//SLOTS


def select(source):
    """Choose four nested calibration geometries using lengths alone."""
    if np.shape(source) != (data.SOURCE, 2):
        raise ValueError('Expected the 17 source lengths')
    x = np.log(source/source[-1])
    # Start at the reference, then vary the aspect ratio. Complete the
    # design with the pair spanning the largest joint log-length variation.
    first = [len(source)-1, int(np.argmax(abs(x[:, 0]-x[:, 1])))]
    rest = [i for i in range(len(source)) if i not in first]
    def spread(pair):
        rows = x[first+list(pair)]
        centered = rows-rows.mean(0)
        return np.linalg.det(centered.T@centered)
    return first+list(max(combinations(rest, 2), key=spread))


def _common(laws):
    index = int(np.argmax(np.bincount([law.index+1 for law in laws])))-1
    keep = [i for i, law in enumerate(laws) if law.index == index]
    factor = float(np.median([laws[i].factor for i in keep]))
    return index, factor, keep


def pool(donors):
    """Retain powers and amplitudes with majority support across independent fits."""
    if len(donors) != DONORS:
        raise ValueError('Expected three donor models')
    index, factor, keep = _common(donors)
    center = np.exp(np.mean([np.log(donors[i].center) for i in keep], axis=0))
    groups = {}
    for i in keep:
        donor = donors[i]
        shift = np.log(center/donor.center)
        for j, k, pieces, _ in donor.terms:
            row = np.array(pieces, float)
            row[:, 0] *= np.exp(row[:, 1:]@shift)
            group = groups.setdefault((j, k, len(row)), [])
            # Match two-component sums by powers, independent of component order.
            if len(row) == 2 and group:
                def cost(pair):
                    return np.sum((pair[:, 1:]-group[0][:, 1:])**2)
                if cost(row[::-1]) < cost(row):
                    row = row[::-1]
            group.append(row)
    terms = [[j, k, np.median(rows, axis=0).tolist()]
             for (j, k, _), rows in sorted(groups.items()) if len(rows) > DONORS//2]
    return dict(center=center.tolist(), index=index, factor=factor, terms=terms)


def predict(model, lengths):
    """Evaluate either the stored donor memory or a calibrated copy."""
    x = np.log(lengths/np.asarray(model['center']))
    weights = np.zeros((SIZE, 2))
    for j, k, pieces in model['terms']:
        weights[j, k] = sum(c*np.exp(a*x[0]+b*x[1]) for c, a, b in pieces)
    return Law(weights, model['index'], model['factor'])


def calibrate(memory, lengths, laws):
    """Hold powers fixed. A single observation retains the donor mixture ratio."""
    if len(laws) not in (1, 2, 4) or np.shape(lengths) != (len(laws), 2):
        raise ValueError('Expected a matched calibration budget')
    index, factor, keep = _common(laws)
    if index != memory['index']:
        # Numerators with different denominators are not comparable.
        return fresh(lengths, laws)
    x = np.log(np.asarray(lengths)[keep]/memory['center'])
    weights = np.stack([laws[i].weights for i in keep])
    terms = []
    for j, k, pieces in memory['terms']:
        row = np.array(pieces, float)
        basis = np.exp(x@row[:, 1:].T)
        values = weights[:, j, k]
        coeff, _, rank, _ = np.linalg.lstsq(basis, values, rcond=.01)
        if rank == len(row):
            row[:, 0] = coeff
        else:
            old = basis@row[:, 0]
            row[:, 0] *= (old@values)/max(old@old, 1.e-18)
        terms.append([j, k, row.tolist()])
    return dict(center=memory['center'], index=index, factor=factor, terms=terms)


def fresh(lengths, laws):
    """Estimate one power per coefficient from this family's anchors alone."""
    index, factor, keep = _common(laws)
    x = np.log(np.asarray(lengths)[keep])
    center = x.mean(0)
    raw = np.stack([laws[i].weights for i in keep])
    terms = []
    for j, k in np.argwhere(np.count_nonzero(raw, axis=0) > len(x)//2):
        values = raw[:, j, k]
        sign = np.sign(np.median(values))
        good = values*sign > 0.
        if good.sum() <= len(x)//2:
            continue
        # With two bodies use the minimum-norm slope along their separation.
        z, y = x[good], np.log(abs(values[good]))
        slope = np.linalg.lstsq(z-z.mean(0), y-y.mean(), rcond=1.e-8)[0]
        if abs(slope).max() > 12.:
            slope[:] = 0.
        c = sign*np.exp(y.mean()+(center-z.mean(0))@slope)
        terms.append([int(j), int(k), [[float(c), *slope.tolist()]]])
    return dict(center=np.exp(center).tolist(), index=index, factor=factor, terms=terms)


def transfer(memory, source, fits, targets):
    """The full-data benchmark is fitted last. Smaller arms only see their prefixes."""
    order = select(source)
    laws = {'carry0': [predict(memory, pair) for pair in targets]}
    for n in (1, 2, 4):
        lengths = source[order[:n]]
        anchors = [fits[i] for i in order[:n]]
        model = calibrate(memory, lengths, anchors)
        if n == 2:
            calibrated = model
        laws[f'carry{n}'] = [predict(model, pair) for pair in targets]
        laws[f'near{n}'] = [anchors[np.linalg.norm(np.log(lengths/pair), axis=1).argmin()]
                            for pair in targets]
        if n > 1:
            own = fresh(lengths, anchors)
            laws[f'fresh{n}'] = [predict(own, pair) for pair in targets]
    full = scaling_fit.fit(source, fits)
    laws['full17'] = [full.predict(pair) for pair in targets]
    return laws, calibrated, order


def forecast(laws, base):
    """Evaluate individual targets only after all flights."""
    queries = stream(base, 61003).uniform(-1., 1., (data.TARGET, 128, 5))*[np.pi, np.pi, 10., 10., 5.]
    y = np.array([[law(z) for law, z in zip(laws[key], queries, strict=True)] for key in METHODS])
    if not np.isfinite(y).all():
        raise ValueError('Invalid forecast')
    return (((y-y[-1])**2).mean(2) <= .10**2*(y[-1]**2).mean(1)).all(2)


def run(study, base, n, rank, guard, trace=None):
    if study != '061' or n != SLOTS:
        raise ValueError('Expected one complete transfer block')
    donors, fast = [], []
    for donor in range(base+1, base+1+DONORS):
        p, rods, _ = data.split(donor)
        old, speed = data.observe(donor, p, rods, guard)
        fast.append(speed)
        donors.append(scaling_fit.fit(rods, old))
    memory = pool(donors)
    stale = old[-1]  # last donor's measured reference equation
    params, source, targets = data.split(base)
    fits, speed = data.observe(base, params, source, guard)
    fast.append(speed)
    laws, calibrated, order = transfer(memory, source, fits, targets)
    laws['stale'] = [stale]*data.TARGET
    seed = int(stream(base, 61001).integers(2**31))
    plans = solutions(laws, seed, guard)
    laws['oracle'] = [acceleration(params, pair) for pair in targets]
    plans.update(solutions({'oracle': laws['oracle']}, seed, guard))
    # Only the evaluator has access to the plant and to all competing plans.
    bank = [plans[k] for k in METHODS]
    noise = stream(base, 61002).normal(size=(data.TARGET, TOTAL, 4))*SENSOR
    rods = np.broadcast_to(targets[:, None], (data.TARGET, TOTAL, 2))
    initial = np.tile(DOWN, (data.TARGET, 1))
    x, u = attempt(initial, bank, np.tile(params, (data.TARGET, 1)), rods, noise, rank, guard)
    if not np.isfinite(x).all() or not np.isin(u, planner.TORQUES).all():
        raise ValueError('Invalid flight')
    measured = [score(path) for path in x]
    rows = {key: np.array([m[key] for m in measured]) for key in ('settle', 'overspeed')}
    rows['forecast'] = forecast(laws, base)
    rows['feasible'] = np.array([[plan['feasible'] for plan in group] for group in bank])
    evidence = dict(base=base, targets=targets.tolist(), source_speed=np.concatenate(fast).tolist())
    for key, bits in rows.items():
        label = 'settled' if key == 'settle' else key
        evidence[label] = dict(zip(METHODS, bits.tolist(), strict=True))
    rows.update({key: rows['settle'][:, sl] for key, sl in SPLITS.items()})
    for key in ('outside1', 'outside4'):
        rows[key] = rows['outside'][[METHODS.index(m) for m in GROUPS[study][key]]]
    rows['source_speed'] = [evidence['source_speed']]
    totals = {key: {m: _count(bits) for m, bits in zip(methods, rows[key], strict=True)}
              for key, methods in GROUPS[study].items()}
    outcomes = {key: {m: ''.join('1' if b else '0' for b in bits)
                      for m, bits in zip(methods, rows[key], strict=True)}
                for key, methods in GROUPS[study].items()}
    result = dict(study=study, base=base, seed=seed, memory=memory, calibrated=calibrated,
                  source=source.tolist(), order=order, source_steps=data.STEPS,
                  target_probes=0, evidence=evidence, outcomes=outcomes)
    if trace is not None:
        trace.update(evidence=evidence, scores=totals)
    return totals, result
