"""Verify borrowed directions with a bounded series of ordinary reset calls."""
from dataclasses import dataclass

import numpy as np

import spectrum
import spectrum_choice as choice
from spectrum_conflict import suspects
from spectrum_coverage import questions
import spectrum_guided
import spectrum_plan
from spectrum_sensitivity import dependencies


@dataclass(frozen=True)
class Request:
    start: np.ndarray
    goal: np.ndarray
    steps: int
    reachable: bool
    decision: choice.Decision
    candidates: int | None

    def priority(self):
        """Fund a missing model first, then contradictions, then sensitivity."""
        d = self.decision
        if d.model is None:
            return (0, d.unmeasured)
        if d.incompatible:
            return (1, self.candidates)
        # Use integer arithmetic to compare estimated risk per unit price.
        if d.action == 'ask':
            return (2, -(d.risk_numerator * 1024 // (d.risk_denominator * max(1, d.price))))
        return (3, 0)


@dataclass(frozen=True)
class Recovery:
    decision: choice.Decision
    observed: int
    conflicts: int
    replaced: bool
    pending: tuple | None
    plan: spectrum_plan.Plan | None
    forecast: np.ndarray | None
    certified: bool
    unresolved: int
    work: dict


def _prepare(world, start, goal, steps, reachable):
    start, goal = spectrum._board(start).copy(), spectrum._board(goal).copy()
    decision = world.decide(start, goal, steps, reachable=reachable)
    count = None
    if decision.incompatible:
        m = decision.model
        count = int((suspects(m.links, start, goal, steps) & ~m.measured).sum())
    return Request(start, goal, steps, reachable, decision, count)


def _remaining(world, first=None):
    """Prefer the proposed test while retaining the shortest completion."""
    known, _ = world.observations()
    scores = None
    if first is not None:
        cmd, board = first
        scores = np.zeros(spectrum.SHAPE, dtype=np.int64)
        scores[..., cmd] = board
    try:
        return questions(known, scores)[0]
    except spectrum.NeedObservation:
        # An irregular partial map may need repeat readings. The ordinary
        # stripes still guarantee progress, including on either missing axis.
        return first if first is not None else world.next_probe()


def _collect(world, request, read, limit):
    """Only the callback can supply evidence. Interrupted work stays resumable."""
    d = request.decision
    if d.action != 'ask':
        return 0, None
    used = 0
    while world.status()['measured'] < 1152:
        if d.model is None:
            # Once an ambiguity has been resolved, a surviving rule can still
            # contradict a promised endpoint. Inspect it before stopping.
            try:
                model = world.resolve(allow_transfer=True)
            except spectrum.NeedObservation:
                model = None
            if model is None:
                status = world.status()
                if status['conflicts'] and all(status['conflicts'].values()):
                    query = _remaining(world)
                else:
                    query = world.next_probe(allow_transfer=True)
            elif request.reachable and suspects(model.links, request.start, request.goal,
                                                request.steps) is not None:
                query = _remaining(world)
            else:
                break
        else:
            if used and not d.incompatible and not world.status()['conflicts'][d.model.rule_id]:
                break
            query = _remaining(world, d.query if used == 0 else None)
        if read is None or used >= limit:
            return used, query
        cmd, board = query
        reply = read(board.copy(), cmd)
        if not world.observe(cmd, board, reply):
            raise RuntimeError('Verification gained no readings')
        used += 1
    return used, None


def _finish(world, request, used, pending, *, require_reply=False):
    """Use the old search allowance even when its reading was reassigned."""
    d = request.decision
    first = d.first
    start, goal, steps = request.start, request.goal, request.steps
    status = world.status()
    conflicts = 0
    if d.model is not None:
        conflicts = status['conflicts'].get(d.model.rule_id, 0)
    elif len(status['conflicts']) == 1:
        # A saved partial repair may already have rejected its only packet.
        conflicts = next(iter(status['conflicts'].values()))
    replaced = bool(used and conflicts and status['measured'] == 1152)
    work = dict(initial=first.expanded if first else 0, graph=0, packed=0, projected=0)

    def abstain():
        return Recovery(d, used, conflicts, replaced, pending, None, None, False,
                        1152-status['measured'], work)

    if require_reply and pending is not None:
        return abstain()
    try:
        model = world.resolve(allow_transfer=True)
    except spectrum.NeedObservation:
        return abstain()
    changed = d.model is None or not np.array_equal(model.links, d.model.links)
    if request.reachable and not model.measured.all():
        if d.incompatible and not changed:
            return abstain()
        if changed and suspects(model.links, start, goal, steps) is not None:
            return abstain()
    if first is None:
        first = model.plan(start, goal, steps)
        work['initial'] = first.expanded
    elif changed:
        # Keep the first route as a candidate, discard its obsolete score.
        end = model.forecast(start, first.commands)[-1]
        end.setflags(write=False)
        distance = int((end != goal).sum())
        first = spectrum_plan.Plan(first.commands, end, distance == 0,
                                   first.expanded+steps, distance)
        work['rescore'] = steps
    best = first
    if not first.exact:
        best, counts = spectrum_guided.retry(model.links, start, goal, first,
                                             width=24 if d.action == 'ask' else 48)
        work.update(counts)
    forecast = model.forecast(start, best.commands)
    unknown = int((dependencies(start, best.commands, forecast) & ~model.measured).sum())
    return Recovery(d, used, conflicts, replaced, pending, best, forecast, unknown == 0,
                    unknown, work)


def repair(world, start, goal, steps, reset_and_step=None, *, max_resets=3, reachable=False):
    """Buy additional measurements only for a requested observation or repair.

    Rejected rules remain rejected. If no consistent model is available after
    the allowance, return no plan. A pending query can be resumed via observe().
    With no callback return an outstanding question instead of guessing.
    """
    if type(max_resets) is not int or max_resets < 0:
        raise ValueError('Expected a nonnegative reset limit')
    request = _prepare(world, start, goal, steps, reachable)
    used, pending = _collect(world, request, reset_and_step, max_resets)
    return _finish(world, request, used, pending, require_reply=reset_and_step is None)


def _allocate(requests, collect, budget):
    """One account for independent layouts. No task outcomes enter the order."""
    if budget is None:
        budget = sum(r.decision.action == 'ask' for r in requests)
    if type(budget) is not int or budget < 0:
        raise ValueError('Expected a nonnegative reset budget')
    results = [None]*len(requests)
    for i in sorted(range(len(requests)), key=lambda j: requests[j].priority()):
        limit = min(budget, 3)
        spent, result = collect(i, limit)
        if not 0 <= spent <= limit:
            raise RuntimeError('Observation allowance exceeded')
        results[i] = result
        budget -= spent
    return results


def repair_batch(tasks, reset_and_step, *, budget=None, reachable=False):
    """Return recoveries in input order for independent (world, start, goal, steps).

    The callback takes (index, board, command). By default reassign the total
    number of one-reset requests, spending at most three on any one layout.
    The reachability promise applies to every task when enabled.
    """
    tasks = list(tasks)
    if len({id(task[0]) for task in tasks}) != len(tasks):
        raise ValueError('Expected separate worlds')
    if not callable(reset_and_step):
        raise ValueError('Provide a reset callback for this batch')
    requests = [_prepare(*task, reachable) for task in tasks]

    def collect(i, limit):
        def read(x, b):
            return reset_and_step(i, x, b)
        result = _collect(tasks[i][0], requests[i], read, limit)
        return result[0], result

    receipts = _allocate(requests, collect, budget)
    return [_finish(task[0], req, *receipt)
            for task, req, receipt in zip(tasks, requests, receipts, strict=True)]
