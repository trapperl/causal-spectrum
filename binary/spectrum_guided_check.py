"""Paired 32-move comparison. Hold one initial decision fixed across both retries."""
import argparse
import json
from math import comb
from pathlib import Path
import platform
import sys
from time import process_time_ns
from unittest.mock import patch

import numpy as np

import spectrum_check as previous
import spectrum_demo as demo
import spectrum_guided
import spectrum_plan
import world126

ROOT = 42852000
COUNT = 32
LIMIT_NS = 2_500_000_000
ARMS = ('original', 'wider', 'guided')
SAVED = Path(__file__).resolve().parents[1]/'results/spectrum/planning.json'


def _beam(model, start, goal, width):
    """Count actual projection work, including reductions due to merged boards."""
    project = spectrum_plan._Flow.project
    updates = 0

    def counted(flow, boards, remaining):
        nonlocal updates
        updates += len(boards)*remaining
        return project(flow, boards, remaining)

    with patch.object(spectrum_plan._Flow, 'project', counted):
        before = process_time_ns()
        plan = model.plan(start, goal, 32, width=width)
        elapsed = process_time_ns()-before
    return plan, updates, elapsed


def _check_work(stats):
    if (not 0 <= stats['graph'] <= 2622 or min(stats['projected'], stats['packed']) < 0
            or stats['packed']+stats['projected'] > 32864):
        raise ValueError('Guided retry exceeded its work allowance')


def trial(seed):
    actual, model, count = previous._layout(seed, False)
    start, witness = demo._challenge(seed, 20)
    goal = demo._replay(actual, start, witness)[-1]
    first, projected, initial = _beam(model, start, goal, 16)
    decisions = {'original': first}
    costs = {'original': initial}
    base = dict(graph_steps=first.expanded, projected=projected, packed=0, cuts=0, endings=0)
    work = {'original': base}

    for name in (ARMS[1:] if seed % 2 else ARMS[:0:-1]):
        plan, extra = first, 0
        work[name] = base.copy()
        if not first.exact:
            if name == 'wider':
                plan, projected_more, extra = _beam(model, start, goal, 48)
                work[name]['graph_steps'] += plan.expanded
                work[name]['projected'] += projected_more
            else:
                before = process_time_ns()
                plan, stats = spectrum_guided.retry(model.links, start, goal, first)
                extra = process_time_ns()-before
                _check_work(stats)
                work[name]['graph_steps'] += int(stats['graph'])
                for key in ('projected', 'packed', 'cuts', 'endings'):
                    work[name][key] += int(stats[key])
                if plan.expanded != work[name]['graph_steps']+64*work[name]['packed']:
                    raise ValueError('Retry graph accounting disagrees with plan')
                if 'repair' in stats:
                    work[name].update(repair=stats['repair'], before_repair=stats['before_repair'])
        costs[name] = initial+extra
        decisions[name] = plan if plan.distance < first.distance else first

    rows = {}
    for name, answer in decisions.items():
        if len(answer.commands) != 32 or any(bit not in (0, 1) for bit in answer.commands):
            raise ValueError('Expected 32 binary commands')
        path = demo._replay(actual, start, answer.commands)
        predicted = model.forecast(start, answer.commands)
        np.testing.assert_array_equal(predicted[-1], answer.end)
        if answer.distance != np.count_nonzero(answer.end != goal):
            raise ValueError('Forecast distance disagrees with plan')
        rows[name] = dict(commands=''.join(map(str, answer.commands)),
                          distance=int((goal != path[-1]).sum()),
                          wrong_forecast_cells=int((predicted != path).sum()), **work[name])
    return dict(seed=seed, boards=count, shared=False, plans=rows), costs


def _paired(guided, wider):
    pairs = list(zip(guided, wider, strict=True))
    g = sum(a and not b for a, b in pairs)
    w = sum(b and not a for a, b in pairs)
    n = g+w
    tail = sum(comb(n, j) for j in range(min(g, w)+1))
    return dict(guided_only=g, wider_only=w, both=sum(a and b for a, b in pairs),
                neither=sum(not (a or b) for a, b in pairs),
                p_two_sided=min(1.0, 2*tail/2**n))


def summarize(rows, times):
    """Score available answers at the deadline. Charge all work actually done."""
    summary = {}
    hits = {}
    for name in ARMS:
        summary[name] = {key: sum(r['plans'][name][key] for r in rows)
                         for key in ('graph_steps', 'projected', 'packed', 'cuts', 'endings')}
        errors, cells, late, missing = 0, 0, 0, 0
        hits[name] = []
        for row, cost in zip(rows, times, strict=True):
            late += int(cost[name] > LIMIT_NS)
            chosen = name if cost[name] <= LIMIT_NS else 'original'
            plan = row['plans'][chosen]
            available = cost['original'] <= LIMIT_NS
            hits[name].append(available and plan['distance'] == 0)
            if available:
                errors += plan['wrong_forecast_cells']
                cells += plan['distance']
            else:
                missing += 1
        summary[name].update(exact=sum(hits[name]), late=late, missing=missing,
                             endpoint_errors=cells, wrong_forecast_cells=errors,
                             total_cpu_ns=sum(t[name] for t in times))
    return summary, _paired(hits['guided'], hits['wider'])


def _verify_controls(rows, saved):
    for row, old in zip(rows, saved, strict=True):
        if any(row[k] != old[k] for k in ('seed', 'boards', 'shared')):
            raise ValueError('Development worlds changed')
        for name in ('original', 'wider'):
            expected = old['plans'][name]
            if any(row['plans'][name][k] != v for k, v in expected.items()):
                raise ValueError(f"Changed {name} decision on seed {old['seed']}")


def run(development):
    world126.tables()
    if development:
        saved = json.loads(SAVED.read_bytes())['rows']
        seeds = [row['seed'] for row in saved]
    else:
        seeds = range(ROOT, ROOT+COUNT)
    rows, times = zip(*(trial(seed) for seed in seeds), strict=True)
    if development:
        _verify_controls(rows, saved)
    result = dict(development=development, cpu_limit_ns=LIMIT_NS, rows=list(rows))
    summary, paired = summarize(rows, times)
    timing = dict(summary=summary, paired=paired, cpu_ns=list(times),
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
