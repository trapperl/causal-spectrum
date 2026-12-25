"""Offline beam diagnostic for the recorded development goal only.

Write the deterministic trace to stdout and process measurements to stderr.
The planner sees the final goal. Only the subsequent replay inspects the
generating word and its intermediate states. Other words may also succeed.
"""
import json
from pathlib import Path
import platform
import sys
from time import perf_counter_ns

import numpy as np

import spectrum_demo as demo
import spectrum_plan as planner
import world126

SAVED = Path(__file__).resolve().parents[1]/'results/spectrum/demo.json'


def replay(links, start, goal, width, decision, witness):
    """Rebuild the locked beam with Python sorting and inspect board equivalence."""
    path = demo._replay(links, start, witness)
    if len(witness) != len(decision.commands) or not np.array_equal(path[-1], goal):
        raise ValueError('The witness must reach this goal at the same horizon')
    flow = planner._Flow(links)
    words, boards = [()], start[None].astype('u1')
    levels = []
    for depth, target in enumerate(path, 1):
        remaining = len(path)-depth
        children = np.concatenate([world126.predict(boards, links, b) for b in (0, 1)])
        labels = [word+(b,) for b in (0, 1) for word in words]
        representatives = {}
        for i in sorted(range(len(labels)), key=labels.__getitem__):
            representatives.setdefault(children[i].tobytes(), i)
        order = list(representatives.values())
        limit = width if remaining else 1
        costs = {}
        updates = 0
        if not remaining:
            costs = {i: int(np.count_nonzero(children[i] != goal)) for i in order}
        elif len(order) > width:
            mass = flow.project(children[order], remaining)
            correct = np.where(goal.ravel(), mass, planner.Q-mass)
            costs = dict(zip(order, map(int, planner._COST[correct].sum(1)), strict=True))
            updates = len(order)*remaining
        if costs:
            order.sort(key=lambda i: (costs[i], labels[i]))
        keep = order[:limit]
        boards = children[keep]
        words = [labels[i] for i in keep]

        # Inspection only. A merged word can still have its exact state retained.
        prefix = witness[:depth]
        idx = representatives.get(target.astype('u1').tobytes())
        if prefix not in labels:
            word_status = 'absent'
        elif idx is None or not np.array_equal(children[labels.index(prefix)], target):
            raise ValueError('The graph and simulator disagree on the witness')
        elif labels[idx] != prefix:
            word_status = 'merged'
        else:
            word_status = 'kept' if idx in keep else 'discarded'
        levels.append(dict(depth=depth, expanded=len(labels), merged=len(labels)-len(order),
                           projected=updates, kept=len(keep), witness_word=word_status,
                           witness_board='absent' if idx is None else
                           ('kept' if idx in keep else 'discarded'),
                           rank=order.index(idx)+1 if costs and idx is not None else None,
                           score=costs.get(idx), cutoff=costs.get(keep[-1])))
    moves = sum(r['expanded'] for r in levels)
    if (moves != decision.expanded or words[0] != decision.commands
            or not np.array_equal(boards[0], decision.end)
            or np.count_nonzero(boards[0] != goal) != decision.distance):
        raise ValueError('Trace disagrees with the locked planner decision')
    return dict(expanded=moves, projected=sum(r['projected'] for r in levels),
                first_board_loss=next((r['depth'] for r in levels
                                       if r['witness_board'] != 'kept'), None),
                levels=levels)


def development():
    """Measure the complete map, then verify the five-board transfer gives it too."""
    saved = json.loads(SAVED.read_bytes())
    seed = saved['seed']
    actual = demo._layout(seed, 3)
    direct = demo.spectrum.World()
    probes = demo._learn(direct, actual)
    measured = direct.resolve()
    start, witness = demo._challenge(seed, 20)
    goal = demo._replay(actual, start, witness)[-1]
    width = 16
    start_ns = perf_counter_ns()
    decision = measured.plan(start, goal, 32, width)
    elapsed = perf_counter_ns()-start_ns
    expected = saved['receiver']['goals']['32']['combined']
    if (''.join(map(str, decision.commands)) != expected['commands']
            or decision.distance != expected['actual_distance']
            or decision.expanded != expected['expanded']):
        raise ValueError('Changed baseline')
    shared = demo.spectrum.World()
    for role in (2, 1):
        source = demo.spectrum.World()
        demo._learn(source, demo._layout(seed, role))
        shared.offer(source.export_rule())
    questions = demo._learn(shared, actual, transfer=True)
    transferred = shared.resolve(allow_transfer=True)
    np.testing.assert_array_equal(transferred.links, measured.links)
    if questions != saved['receiver']['target_probes'] or demo._score(
            transferred, actual, start, goal, 32) != expected:
        raise ValueError('Changed transfer replay')
    then = perf_counter_ns()
    record = replay(measured.links, start, goal, width, decision, witness)
    record.update(seed=seed, width=width, measured_boards=len(probes),
                  transfer_boards=len(questions), decision=expected)
    timing = dict(measured_plan_ns=elapsed, diagnostic_ns=perf_counter_ns()-then,
                  python=platform.python_version(), numpy=np.__version__, system=platform.system())
    if sys.platform.startswith('linux'):
        import resource
        timing['process_peak_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return record, timing


if __name__ == '__main__':
    data, metrics = development()
    print(json.dumps(data, sort_keys=True, indent=2))
    print(json.dumps(metrics, sort_keys=True), file=sys.stderr)
