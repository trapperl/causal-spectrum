"""Decide whether to observe, extend search or use an existing 24×24 plan.

Only an explicit reply updates the live World. A modified transfer is a
temporary hypothesis and cannot be exported or promoted to direct evidence.
"""
from dataclasses import dataclass

import numpy as np

import forest130
import spectrum
from spectrum_conflict import suspects
import spectrum_guided
import spectrum_plan
from spectrum_sensitivity import dependencies, impact


@dataclass(frozen=True)
class Decision:
    action: str
    reason: str
    query: tuple | None
    first: spectrum_plan.Plan | None
    model: spectrum.Snapshot | None
    exposed: int
    unmeasured: int
    impact_sum: int
    risk_numerator: int
    risk_denominator: int
    price: int
    incompatible: bool


@dataclass(frozen=True)
class Outcome:
    decision: Decision
    plan: spectrum_plan.Plan | None
    forecast: np.ndarray | None
    certified: bool
    unresolved: int
    observed: int
    revised: bool
    work: dict


def _question(known, costs, candidates=None):
    """Maximize covered endpoint change. Break equal scores by fresh readings."""
    # A board contains 144 readings. One changed cell outweighs every tie.
    priority = 145*costs+(~known)
    if candidates is not None:
        # One suspect outweighs the maximum secondary score on 144 sites.
        priority += (candidates & ~known)*(144*(145*576+1)+1)
    cmd, board, _ = forest130.design(np.ones_like(known[None]), priority[None])
    b, x = int(cmd[0]), board[0]
    return (b, x), int(costs[..., b][x].sum())


def _choose(world, start, goal, steps, *, policy, reachable, risk, price, credit):
    if policy not in ('adaptive', 'fixed', 'think', 'targeted'):
        raise ValueError('Unknown policy')
    if (type(reachable) is not bool or type(steps) is not int or not 1 <= steps <= 32
            or any(type(x) is not int or x < 0 for x in (risk, price, credit)) or risk > 1000):
        raise ValueError('Check steps, reachability and nonnegative integer settings')
    try:
        model = world.resolve(allow_transfer=True)
    except spectrum.NeedObservation:
        # No single tested map is available. A search would assume facts.
        ask = policy != 'think'
        if policy == 'fixed':
            query = _fixed(world)
        else:
            query = world.next_probe(allow_transfer=True) if ask else None
        return Decision('ask' if ask else 'abstain', 'no resolved map', query, None,
                        None, 0, 1152-world.status()['measured'], 0, 0, 1, 0, False)

    first = model.plan(start, goal, steps)
    path = model.forecast(start, first.commands)
    unknown = ~model.measured
    count = int(unknown.sum())
    exposed = int((dependencies(start, first.commands, path) & unknown).sum())
    query, total, incompatible = None, 0, False
    cost = price+min(credit, first.distance)
    action = 'act' if first.exact else 'think'
    reason = 'exact forecast' if first.exact else 'search miss'

    candidates = None
    if reachable and count and not first.exact:
        # Only sound if a reachable goal was explicitly promised.
        candidates = suspects(model.links, start, goal, steps)
        incompatible = candidates is not None
    if policy == 'fixed' and count:
        query, action, reason = _fixed(world), 'ask', 'fixed observation'
    elif policy != 'think' and count:
        if exposed or incompatible or policy == 'targeted':
            scores = impact(model.links, start, first.commands, path, model.measured)
            probe, total = _question(model.measured, scores, candidates)
            if policy == 'targeted' or incompatible or risk*total > 1000*count*cost:
                action, query = 'ask', probe
                reason = ('targeted observation' if policy == 'targeted' else
                          'map contradicts reachable goal' if incompatible else
                          'endpoint sensitivity exceeds price')
            else:
                reason = 'limited benefit of measuring this plan'
    return Decision(action, reason, query, first, model, exposed, count, total,
                    risk*total, 1000*max(1, count), cost, incompatible)


def _fixed(world):
    """First incomplete stripe. Never inspect imported claims to select it."""
    known, _ = world.observations()
    y, x = np.indices((24, 24))
    for b, coordinate in enumerate((x, y)):
        for phase in range(4):
            board = coordinate % 4 == phase
            if (board & ~known[..., b]).any():
                return b, board
    return None


def decide(world, start, goal, steps, *, policy='adaptive', reachable=False,
           risk=500, price=1, credit=2):
    """Inspect the decision without taking a measurement.

    Risk is per thousand for one uniformly located error in a unique transfer.
    Price and credit are in units of endpoint cells. These are preferences,
    not inferred probabilities or guaranteed improvements.
    """
    return _choose(world, spectrum._board(start), spectrum._board(goal), steps,
                   policy=policy, reachable=reachable, risk=risk, price=price, credit=credit)


def _update(world, prior, allow_exception):
    try:
        return world.resolve(allow_transfer=True), False
    except spectrum.NeedObservation:
        if not allow_exception or prior is None or prior.rule_id is None:
            return None, False
        # Opt-in single-exception model. Do not revive the rejected rule in memory.
        known, positive = world.observations()
        if (world.status()['conflicts'].get(prior.rule_id) != 1
                or int(((prior.links ^ positive) & known).sum()) != 1):
            return None, False
        links = np.where(known, positive, prior.links)
        links.setflags(write=False)
        known.setflags(write=False)
        return spectrum.Snapshot(links, known, None), True


def pursue(world, start, goal, steps, reset_and_step=None, *, allow_exception=False,
           **options):
    """Decide, take at most one optional reset, then return a plan or abstain.

    Provide a reset_and_step(board, command) callback to authorize observation.
    With no callback an outstanding question is returned without guessing.
    """
    if type(allow_exception) is not bool:
        raise ValueError('allow_exception must be Boolean')
    start, goal = spectrum._board(start).copy(), spectrum._board(goal).copy()
    choice = decide(world, start, goal, steps, **options)
    first, model = choice.first, choice.model
    observed, revised = 0, False
    work = dict(initial=first.expanded if first else 0, graph=0, packed=0, projected=0)
    if choice.action == 'ask':
        if reset_and_step is None:
            return Outcome(choice, None, None, False, choice.unmeasured, 0, False, work)
        b, x = choice.query
        world.observe(b, x, reset_and_step(x.copy(), b))
        observed = 1
        model, revised = _update(world, model, allow_exception)
    if model is not None and options.get('reachable', False) and not model.measured.all():
        if choice.model is not None and np.array_equal(model.links, choice.model.links):
            contradicted = choice.incompatible
        else:
            contradicted = suspects(model.links, start, goal, steps) is not None
        if contradicted:
            return Outcome(choice, None, None, False, int((~model.measured).sum()),
                           observed, revised, work)
    if model is None:
        return Outcome(choice, None, None, False, 1152-world.status()['measured'],
                       observed, revised, work)

    if first is None:
        first = model.plan(start, goal, steps)
        work['initial'] = first.expanded
    elif observed and not np.array_equal(model.links, choice.model.links):
        # An old distance is invalid on a new map. Score the same commands again.
        end = model.forecast(start, first.commands)[-1]
        end.setflags(write=False)
        distance = int((end != goal).sum())
        first = spectrum_plan.Plan(first.commands, end, distance == 0,
                                   first.expanded+steps, distance)
        work['rescore'] = steps
    best = first
    if not first.exact:
        best, counts = spectrum_guided.retry(model.links, start, goal, first,
                                             width=24 if observed else 48)
        work.update(counts)
    forecast = model.forecast(start, best.commands)
    unresolved = int((dependencies(start, best.commands, forecast) & ~model.measured).sum())
    return Outcome(choice, best, forecast, unresolved == 0, unresolved, observed, revised, work)
