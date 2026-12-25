"""Paired test of information and search. No evaluation labels enter the decision."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from math import comb
from pathlib import Path
import platform
import sys
from time import process_time_ns

import numpy as np

import spectrum
import spectrum_choice_worlds as env
import spectrum_demo as demo
import world126

ROOT = 53182000
PER_KIND = 12
POLICIES = ('adaptive', 'fixed', 'targeted', 'think', 'measured')
SETTINGS = dict(reachable=True, allow_exception=True, risk=500, price=1, credit=2)


def trial(seed, kind):
    world126.tables()
    memory, actual, start, goal, count = env.setup(seed, kind)
    initial = memory.dumps()
    records, timing = {}, {}
    offset = (seed//len(env.KINDS)+seed) % len(POLICIES)
    for policy in POLICIES[offset:]+POLICIES[:offset]:
        book = spectrum.Memory.loads(initial)
        world = book.world('target')
        boards = count
        if policy == 'measured':
            book = spectrum.Memory()
            world = book.world('target')
            boards = len(demo._learn(world, actual))

        calls = []

        def read(board, cmd):
            if calls or policy in ('think', 'measured'):
                raise ValueError('Unexpected observation')
            answer = env.reply(actual, cmd, board)
            calls.append((cmd, board.copy()))
            return answer

        before = process_time_ns()
        outcome = world.pursue(start, goal, 32, read,
                               policy='think' if policy == 'measured' else policy, **SETTINGS)
        timing[policy] = process_time_ns()-before
        decision = outcome.decision
        plan = outcome.plan
        if outcome.observed != len(calls):
            raise ValueError('Observation accounting disagrees')
        question = None
        if calls:
            cmd, board = calls[0]
            question = [cmd, np.packbits(board, bitorder='little').tobytes().hex()]
        observed = book.dumps()
        if spectrum.Memory.loads(observed).dumps() != observed:
            raise ValueError('Changed memory on reload')
        if not calls and policy != 'measured' and observed != initial:
            raise ValueError('Unobserved knowledge persisted')
        if outcome.work['projected']+outcome.work['packed'] > (17920 if calls else 32864):
            raise ValueError('Retry exceeded its ranking allowance')
        row = dict(action=decision.action, reason=decision.reason, observed=len(calls),
                   boards=boards+len(calls), memory_bytes=len(observed), query=question,
                   exposed=decision.exposed, unknown=decision.unmeasured,
                   first_errors=decision.first.distance if decision.first else None,
                   impact=decision.impact_sum, price=decision.price,
                   incompatible=decision.incompatible, revised=outcome.revised,
                   certified=outcome.certified, work=outcome.work, commands=None,
                   forecast_errors=None, endpoint_errors=None, predicted_errors=None,
                   exact=False, false_hit=False, unsupported=None)
        if plan is not None:
            if len(plan.commands) != 32 or any(b not in (0, 1) for b in plan.commands):
                raise ValueError('Invalid action sequence')
            path = demo._replay(actual, start, plan.commands)
            if (not np.array_equal(outcome.forecast[-1], plan.end)
                    or plan.distance != (plan.end != goal).sum()):
                raise ValueError('Forecast does not match plan')
            errors = int((path != outcome.forecast).sum())
            if errors and outcome.certified:
                raise ValueError('Wrong certified path')
            reached = np.array_equal(path[-1], goal)
            row.update(commands=''.join(map(str, plan.commands)), exact=reached,
                       forecast_errors=errors, endpoint_errors=int((path[-1] != goal).sum()),
                       predicted_errors=plan.distance, false_hit=plan.exact and not reached,
                       unsupported=outcome.unresolved)
        records[policy] = row
    peak = None
    if sys.platform.startswith('linux'):
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return dict(seed=seed, kind=kind, initial_boards=count, plans=records), timing, peak


def _paired(rows, control):
    a = b = 0
    for row in rows:
        x, y = (row['plans'][p]['exact'] for p in ('adaptive', control))
        a += int(x and not y)
        b += int(y and not x)
    n = a+b
    p = min(1., 2*sum(comb(n, i) for i in range(min(a, b)+1))/2**n)
    return dict(adaptive_only=a, control_only=b, p_two_sided=p)


def summarize(rows):
    stats = {}
    for policy in POLICIES:
        items = [r['plans'][policy] for r in rows]
        plans = [p for p in items if p['commands'] is not None]
        stats[policy] = dict(
            exact=sum(p['exact'] for p in items), abstain=len(items)-len(plans),
            resets=sum(p['observed'] for p in items), target_boards=sum(p['boards'] for p in items),
            certified=sum(p['certified'] for p in plans), false_hits=sum(p['false_hit'] for p in plans),
            wrong_paths=sum(p['forecast_errors'] > 0 for p in plans),
            wrong_cells=sum(p['forecast_errors'] for p in plans),
            predicted_hits=sum(p['predicted_errors'] == 0 for p in plans),
            endpoint_errors=sum(p['endpoint_errors'] for p in plans),
            max_memory_bytes=max(p['memory_bytes'] for p in items))
    return dict(n=len(rows), stats=stats,
                paired={p: _paired(rows, p) for p in POLICIES[1:]})


def _run(task):
    return trial(*task)


def run(development, workers):
    if development:
        tasks = [(32640100, k) for k in env.KINDS]
    else:
        tasks = [(ROOT+i, env.KINDS[i % len(env.KINDS)])
                 for i in range(PER_KIND*len(env.KINDS))]
    if workers == 1:
        results = list(map(_run, tasks))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_run, tasks))
    rows, times, peaks = zip(*results, strict=True)
    groups = {k: [r for r in rows if r['kind'] == k] for k in env.KINDS}
    summary = {k: summarize(group) for k, group in groups.items()}
    summary['overall'] = summarize(rows)
    summary['one_sender'] = summarize([r for r in rows if r['kind'] in ('valid', 'exception', 'broken')])
    timing = dict(python=platform.python_version(), numpy=np.__version__, system=platform.system(),
                  workers=workers, peak_worker_kib=max(peaks) if peaks[0] else None,
                  cpu_ns=[dict(seed=r['seed'], kind=r['kind'], **t) for r, t in zip(rows, times)],
                  totals_ns={p: sum(t[p] for t in times) for p in POLICIES})
    return dict(groups, summary=summary), timing


def record(directory, records, audit):
    if not audit:
        directory.mkdir(parents=True, exist_ok=True)
    for key, data in records.items():
        path = directory/(key+'.json')
        if audit:
            if json.loads(path.read_bytes()) != data:
                raise ValueError(f'Replay mismatch in {key}')
        else:
            with path.open('x') as f:
                json.dump(data, f, sort_keys=True, separators=(',', ':'))
                f.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('--workers', type=int, default=1, choices=(1, 2, 3))
    parser.add_argument('--development', action='store_true')
    parser.add_argument('--audit', action='store_true')
    args = parser.parse_args()
    data, timing = run(args.development, args.workers)
    record(args.directory, data, args.audit)
    if args.audit:
        print('Replay matched')
    else:
        record(args.directory, {'timing': timing}, False)
        print(json.dumps(data['summary']['overall'], sort_keys=True, indent=2))
