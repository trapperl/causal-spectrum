"""116. Decide what a new observation can identify, using only learner evidence."""
from dataclasses import dataclass
from itertools import permutations, product

import numpy as np

import scope_consistency as local
import scope_harmonic as harmonic
import scope_parity as parity


N = local.N
SITES = np.arange(N*N)


def _rows(options, x, y):
    """Keep arrival equations and pin choices implied by observed departures."""
    rows = [(m, r) for m, r in parity.equations(options, x, y) if m or r]
    before, after = x.ravel(), y.ravel()
    filled = (before == 0) & (after == 1)
    matches = filled[options] == (after == 0)[:, None]
    sending = before == 1
    if (sending & ~matches.any(1)).any():
        raise ValueError('No possible link for an observed grain')
    for i in np.flatnonzero(sending & (matches.sum(1) == 1)).tolist():
        rows.append((1 << i, int(matches[i, 1])))
    return rows


@dataclass
class Belief:
    labels: np.ndarray  # pairs in the first command's inferred ordering
    targets: np.ndarray  # command x origin x option
    rows: list
    fallback: np.ndarray
    info: dict

    def update(self, observation=None, spatial=True):
        rows = self.rows
        if observation is not None:
            bit, x, y = observation
            rows = rows + _rows(self.targets[bit], x, y)
        rank, facts = parity.eliminate(rows)
        labels = self.labels.copy()
        for i, value in facts.items():
            labels[i] = labels[i, value]
        uncertain = labels[:, 0] != labels[:, 1]
        if spatial:
            choices, weight = harmonic.estimate(labels)
        else:
            choices, weight = self.fallback, np.ones(len(labels))
        choices = parity.complete(rows, choices, weight)
        return self.targets[:, SITES, choices], uncertain, weight, rank


def _packing(independent, options):
    """Lower bound on surviving bits for ANY one board with this command."""
    taken = set()
    count = 0
    for i in np.flatnonzero(independent).tolist():
        a, b = options[i]
        if independent[a] and independent[b] and taken.isdisjoint((i, a, b)):
            # Missing a grain hides its choice. Placing all three hides i.
            taken.update((i, a, b))
            count += 1
    return count


def neighbor_signal(labels):
    """Chance-corrected neighbor agreement among certified sites only."""
    field = labels[:, 0].reshape(N, N)
    fixed = (labels[:, 0] == labels[:, 1]).reshape(N, N)
    samples = []
    for axis in (0, 1):
        valid = fixed & np.roll(fixed, 1, axis)
        samples.append(np.stack([field[valid], np.roll(field, 1, axis)[valid]]))
    edges = np.concatenate(samples, axis=1)
    if edges.shape[1] < 48:
        return 0.
    p = np.bincount(edges.ravel(), minlength=3)/edges.size
    chance = np.sum(p*p)
    observed = np.mean(edges[0] == edges[1])
    return round(float((observed-chance)/(1-chance)), 8) if chance < 1 else 0.


def deduce(views, offsets, pins, baseline):
    """Use 115's local constraints, then change to binary choice coordinates.

    This extension requires three distinct offsets, a unique correspondence
    and at most two surviving labels per site. Otherwise abstain from the
    extension. The study retains those worlds and still scores the forecasts.
    """
    if any(len(k) != 3 for k in offsets):
        return None, 'incomplete'
    masks, count = local.solve(views, offsets, pins)
    if count != 1:
        return None, 'alignment'
    orders = [order for order in permutations(range(3))
              if np.array_equal(masks[0], masks[1][list(order)])]
    if len(orders) != 1 or masks[0].sum(0).max() > 2:
        return None, 'support'
    sizes = masks[0].sum(0)
    labels = np.stack([masks[0].argmax(0), 2-masks[0][::-1].argmax(0)], axis=1)
    align = [local.addresses(offsets[0]), local.addresses(offsets[1])[list(orders[0])]]
    targets = np.array([a[labels, SITES[:, None]] for a in align])
    rows = []
    blocked = sizes == 2
    solo = []
    for v, k, pin, opt in zip(views, offsets, pins, targets, strict=True):
        single, _ = local.solve([v], [k], [pin])
        solo.append(int((single[0].sum(0) > 1).sum()))
        panel = v.x.reshape(4, -1)
        blocked &= (panel[panel.argmax(0)[:, None], opt] == 1).all(1)
        if (sizes == 2).any():
            for x, y in zip(v.x, v.y, strict=True):
                rows.extend(_rows(opt, x, y))
    # At these origins BOTH possibilities would be blocked under BOTH
    # commands, regardless of other labels. This is a visible certificate
    # of freedom if a compatible assignment exists.
    rank, facts = parity.eliminate(rows)
    ok = int((sizes == 2).sum())
    if blocked.sum() > ok-rank:
        raise ValueError('Blocked choices constrained by an arrival')
    packing = [_packing(blocked, t) for t in targets]
    info = dict(order=list(orders[0]), solo=solo, binary=ok, rank=rank, forced=len(facts),
                independent=int(blocked.sum()), free_upper=ok-rank, packing=packing,
                signal=neighbor_signal(labels))
    fallback = (targets[0, :, 1] == baseline[0][0]).astype(int)
    return Belief(labels, targets, rows, fallback, info), 'ready'


def _residue(origins, targets):
    """Find a short proof that all candidate landings are open and disjoint.

    Project the torus to a cyclic group. One source color and distinct
    nonzero displacement colors suffice since translations are bijections.
    """
    y, x = divmod(origins, N)
    dest = targets[origins]
    shifts = np.unique(((dest//N-y[:, None]) % N)*N + (dest % N-x[:, None]) % N)
    dy, dx = divmod(shifts, N)
    for k in (3, 4, 6, 8, 12):
        for a, b in product(range(k), repeat=2):
            delta = (a*dy+b*dx) % k
            if 0 in delta or len(set(delta)) != len(delta):
                continue
            colors = (a*y+b*x) % k
            if (colors == colors[0]).all():
                return [k, a, b, int(colors[0])]
    return None


@dataclass
class Plan:
    bit: int
    x: np.ndarray
    gain: int
    guaranteed: int
    kind: str
    residue: list | None
    direct: int


def panel(belief, bit, origins, kind):
    x = np.zeros((N, N), 'u1')
    x.flat[origins] = 1
    history = [(m, 0) for m, _ in belief.rows]
    proposed = parity.equations(belief.targets[bit], x)
    rank, fixed = parity.eliminate(history+proposed)
    gain = rank-belief.info['rank']
    guaranteed = len(fixed)-belief.info['forced']
    proof = _residue(origins, belief.targets[bit]) if guaranteed >= len(origins) else None
    unit = {m.bit_length()-1 for m, _ in proposed if m.bit_count() == 1}
    already = parity.eliminate(history)[1]
    return Plan(bit, x, gain, guaranteed, kind, proof, len(unit-already.keys()))


def _prune(origins, options, weight):
    """Free destinations by dropping high-confidence blockers.

    A blocked origin and its two targets forbid full recovery of all
    three on the same board. Delete one member from each remaining triple,
    preferring to preserve low-confidence questions.
    """
    keep = np.zeros(len(options), bool)
    keep[origins] = True
    triples = [(i, a, b) for i, (a, b) in zip(origins.tolist(), options[origins].tolist())
               if keep[a] and keep[b]]
    if triples:
        degree = np.bincount(np.ravel(triples), minlength=len(keep))
        for t in triples:
            if all(keep[i] for i in t):
                keep[max(t, key=lambda i: (degree[i], weight[i], i))] = False
    return np.flatnonzero(keep)


def _best(belief, origins, weight, prune):
    if not len(origins):
        return None
    for bit, targets in enumerate(belief.targets):
        proof = _residue(origins, targets)
        if proof is not None:
            # Every selected option can be read off directly. Other
            # constraints may also fix choices outside this subset.
            result = panel(belief, bit, origins, 'residue')
            if result.guaranteed < len(origins):
                raise ValueError('Rank contradicts separation certificate')
            return result
    candidates = [panel(belief, b, origins, 'all') for b in (0, 1)]
    if prune:
        for b, result in enumerate(candidates.copy()):
            if result.guaranteed < len(origins):
                smaller = _prune(origins, belief.targets[b], weight)
                if len(smaller) < len(origins):
                    candidates.append(panel(belief, b, smaller, 'pruned'))
    return max(candidates, key=lambda p: (p.guaranteed, p.gain, -int(p.x.sum()), -p.bit))


def plan(belief, uncertain, weight, rng):
    """Lock all arms before seeing any response. Only controls receive RNG."""
    origins = np.flatnonzero(uncertain)
    if not len(origins):
        return {}
    main = _best(belief, origins, weight, True)
    chosen = np.flatnonzero(main.x)
    uniform = rng.choice(SITES, size=len(chosen), replace=False)
    plans = dict(planned=main, blind=main,
                 fixed=panel(belief, 0, chosen, 'fixed'),
                 random=panel(belief, main.bit, uniform, 'random'))
    low = origins[weight[origins] <= 1/3]
    if len(low):
        subset = rng.choice(origins, size=len(low), replace=False)
        plans.update(sparse=_best(belief, low, weight, False),
                     subset=_best(belief, subset, weight, False))
    return plans

