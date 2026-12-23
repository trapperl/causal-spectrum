"""063. Can a learner select experiments for the particular body it is observing?"""
import numpy as np

import carry_hidden as hidden
from glide_experiment import _count
from glide_scene import stream


LOCAL = 48
PEERS = 4
BUDGET = 4
METHODS = ('active', 'yoked', 'random', 'fixed', 'continuous')
GROUPS = {'063': {prefix+metric: METHODS for prefix in ('two_', 'four_')
                  for metric in hidden.METRICS}}
GROUPS['063'].update({m+'_budget': ('active2', 'fixed4', 'random4', 'active4')
                      for m in ('all', 'forecast')})


def comparisons(study):
    if study != '063':
        raise ValueError('Expected the active study')
    # All four binary methods use the very same first probe and distance vector.
    return (1+(BUDGET-1)*(len(METHODS)-1)+BUDGET)*hidden.BANK


def choose(library, costs, used):
    """Use local leave-one-out tests of the unused binary response signatures.

    Predict each plausible library body's properties from its nearest peers
    under a candidate intervention. The target supplies only past distances.
    """
    n, size = costs.shape
    if (size != len(library.labels) or size < LOCAL or used.shape != (n, len(hidden.PULSES))
            or used.dtype != bool or used.all(1).any() or np.any(costs < 0)):
        raise ValueError('Expected a complete neighborhood and an available pulse')
    near = np.argsort(costs, axis=1, kind='stable')[:, :LOCAL]
    labels = (library.labels[near]-hidden.LOW)/(hidden.HIGH-hidden.LOW)
    loss = np.empty(used.shape)
    for j, signatures in enumerate(library.binary):
        # Each of 48 bits is signed. Dot products recover Hamming distances.
        bits = 2.*signatures[near]-1.
        d = (bits.shape[-1]-bits@bits.transpose(0, 2, 1))*.5
        d[:, np.arange(LOCAL), np.arange(LOCAL)] = np.inf
        peers = np.argsort(d, axis=2, kind='stable')[:, :, :PEERS]
        pred = labels[np.arange(n)[:, None, None], peers].mean(2)
        loss[:, j] = ((labels-pred)**2).mean((1, 2))
    loss[used] = np.inf
    return loss.argmin(1)


def schedule(base, n, method, active=None):
    """Match all budgets and the first intervention. Never repeat a pulse."""
    if method == 'yoked':
        # Reassign complete schedules without observing success or failure.
        if n < 2 or np.shape(active) != (n, BUDGET):
            raise ValueError('Need a complete matched schedule')
        return np.roll(active, 1, axis=0)
    if method == 'random':
        out = np.empty((n, BUDGET), int)
        out[:, 0] = hidden.FIXED[0]
        rest = np.delete(np.arange(len(hidden.PULSES)), hidden.FIXED[0])
        rng = stream(base, 63001)
        out[:, 1:] = rng.permuted(np.broadcast_to(rest, (n, len(rest))), axis=1)[:, :BUDGET-1]
        return out
    if method in ('fixed', 'continuous'):
        return np.tile(hidden.FIXED, (n, 1))
    raise ValueError('Unknown schedule')


def infer(library, base, n, measure, rank, guard):
    """Read one selected pulse per target at a time. No hidden properties here."""
    first = np.full(n, hidden.FIXED[0])
    obs = measure(first)
    initial = {mode: hidden.distances(library, first, obs, rank, mode)
               for mode in ('binary', 'continuous')}
    schedules, predictions = {}, {}
    for method in METHODS:
        mode = 'continuous' if method == 'continuous' else 'binary'
        if method == 'active':
            order = np.empty((n, BUDGET), int)
            order[:, 0] = first
        else:
            order = schedule(base, n, method, schedules['active'])
        used = np.zeros((n, len(hidden.PULSES)), bool)
        used[np.arange(n), first] = True
        costs = initial[mode].copy()
        for t in range(1, BUDGET):
            guard()
            if method == 'active':
                order[:, t] = choose(library, costs, used)
            ids = order[:, t]
            if used[np.arange(n), ids].any():
                raise ValueError('Repeated pulse')
            used[np.arange(n), ids] = True
            costs += hidden.distances(library, ids, measure(ids), rank, mode)
            if t in (1, 3):
                predictions[method, t+1] = hidden.estimate(library.labels, costs)
        schedules[method] = order
    return schedules, predictions


def run(study, base, n, rank, guard, trace=None):
    if study != '063' or n < 16 or n % 16:
        raise ValueError('Expected complete 063 blocks')
    library = hidden.bank(base, guard)
    truth = hidden.targets(base, n)
    def measure(ids):
        return hidden.observe(base, truth, ids)
    order, guesses = infer(library, base, n, measure, rank, guard)
    # All schedules and guesses are committed before any scoring.
    rows = {k: {} for k in GROUPS[study]}
    examples = {}
    for (method, count), pred in guesses.items():
        prefix = 'two_' if count == 2 else 'four_'
        for key, bits in hidden.metrics(truth, pred).items():
            rows[prefix+key][method] = bits
        examples[prefix+method] = pred[:8].tolist()
    for key in ('all', 'forecast'):
        rows[key+'_budget'] = dict(active2=rows['two_'+key]['active'],
                                    fixed4=rows['four_'+key]['fixed'],
                                    random4=rows['four_'+key]['random'],
                                    active4=rows['four_'+key]['active'])
    totals = {g: {k: _count(bits) for k, bits in row.items()} for g, row in rows.items()}
    outcomes = {g: {k: ''.join('1' if b else '0' for b in bits) for k, bits in row.items()}
                for g, row in rows.items()}
    model = dict(study=study, base=base, size=hidden.BANK, local=LOCAL, peers=PEERS,
                 neighbors=hidden.NEIGHBORS, properties=list(hidden.PROPERTIES),
                 truth=truth[:8].tolist(), predictions=examples, outcomes=outcomes,
                 schedules={k: v.tolist() for k, v in order.items()})
    if trace is not None:
        trace.update(schedules=order, predictions=guesses, truth=truth)
    return totals, model
