"""Matched CPU allowance for the integrated planner. The simulator only scores."""
import argparse
import json
from pathlib import Path
import platform
import sys
from time import process_time_ns

import numpy as np

import spectrum_demo as demo
import world126

ROOT = 32640100
COUNT = 32
LIMIT_NS = 2_500_000_000
ARMS = ('original', 'wider', 'connect')


def _layout(seed, share):
    target = demo._layout(seed, 3)
    learner = demo.spectrum.World()
    if share:
        for role in (2, 1):
            source = demo.spectrum.World()
            demo._learn(source, demo._layout(seed, role))
            learner.offer(source.export_rule())
    probes = demo._learn(learner, target, transfer=share)
    return target, learner.resolve(allow_transfer=share), len(probes)


def trial(seed, share=False):
    actual, model, count = _layout(seed, share)
    start, witness = demo._challenge(seed, 20)
    goal = demo._replay(actual, start, witness)[-1]
    t = process_time_ns()
    stream = model.search(start, goal, 32)
    first = next(stream)
    base_time = process_time_ns()-t
    decisions = {'original': first}
    costs = {'original': base_time}
    work = {'original': first.expanded}
    # Both alternatives start with the same first decision and pay its cost.
    for name in (ARMS[1:] if seed % 2 else ARMS[:0:-1]):
        candidate, moves, extra = first, 0, 0
        if not first.exact:
            t = process_time_ns()
            if name == 'connect':
                candidate = next(stream)
                moves = candidate.expanded-first.expanded
            else:
                candidate = model.plan(start, goal, 32, width=48)
                moves = candidate.expanded
            extra = process_time_ns()-t
        costs[name] = base_time+extra
        work[name] = first.expanded+moves
        decisions[name] = candidate if candidate.distance < first.distance else first

    rows = {}
    for name in ARMS:
        answer = decisions[name]
        path = demo._replay(actual, start, answer.commands)
        predicted = model.forecast(start, answer.commands)
        np.testing.assert_array_equal(predicted[-1], answer.end)
        rows[name] = dict(commands=''.join(map(str, answer.commands)), graph_steps=work[name],
                          wrong_forecast_cells=int((predicted != path).sum()),
                          distance=int((goal != path[-1]).sum()))
    return dict(seed=seed, boards=count, shared=share, plans=rows), costs


def summarize(rows, times):
    summary = {}
    for name in ARMS:
        hits, late, cells, expanded, missing = 0, 0, 0, 0, 0
        for row, cost in zip(rows, times, strict=True):
            plan = row['plans'][name]
            late += int(cost[name] > LIMIT_NS)
            expanded += plan['graph_steps']
            if cost['original'] > LIMIT_NS:
                missing += 1
                continue
            if cost[name] > LIMIT_NS:
                plan = row['plans']['original']
            hits += int(plan['distance'] == 0)
            cells += plan['distance']
        summary[name] = dict(exact=hits, late=late, missing=missing, endpoint_errors=cells,
                             graph_steps=expanded,
                             total_cpu_ns=sum(t[name] for t in times))
    return summary


def run(development):
    world126.tables()  # One-time graph compilation is shared.
    seeds = [demo.SEED] if development else range(ROOT, ROOT+COUNT)
    rows, costs = zip(*(trial(i, development) for i in seeds), strict=True)
    result = dict(development=development, cpu_limit_ns=LIMIT_NS, rows=list(rows))
    timing = dict(summary=summarize(rows, costs), cpu_ns=list(costs),
                  python=platform.python_version(), numpy=np.__version__, system=platform.system())
    if sys.platform.startswith('linux'):
        import resource
        timing['peak_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return result, timing


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--development', action='store_true')
    parser.add_argument('--audit', type=Path, help='Replay an existing deterministic record')
    args = parser.parse_args()
    data, timing = run(args.development)
    if args.audit:
        if data != json.loads(args.audit.read_bytes()):
            raise ValueError('Replay mismatch')
        print('Replay matched')
    else:
        print(json.dumps(data, indent=2, sort_keys=True))
    print(json.dumps(timing, indent=2, sort_keys=True), file=sys.stderr)
