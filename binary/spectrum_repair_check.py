"""Compare multi-reading repair to the original decision on equal evidence budgets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import platform
from time import process_time_ns

import numpy as np

import spectrum
import spectrum_choice_worlds as env
import spectrum_demo as demo
import spectrum_repair as repair
import world126

ROOTS = {'original': 53182000, 'fresh': 67415000}
ARMS = ('adaptive', 'pooled', 'local')
PRIOR = Path(__file__).resolve().parents[1]/'results/spectrum/choice'


def _prepare(task):
    seed, kind = task
    world126.tables()
    book, actual, start, goal, initial = env.setup(seed, kind)
    raw = book.dumps()
    world = book.world('target')
    tick = process_time_ns()
    req = repair._prepare(world, start, goal, 32, True)
    elapsed = process_time_ns()-tick
    if book.dumps() != raw:
        raise RuntimeError('Preparing a decision wrote to memory')
    return raw, actual, initial, req, elapsed


def _collect(case, limit):
    raw, actual, _, req, _ = case
    book = spectrum.Memory.loads(raw)
    world = book.world('target')
    probes = []

    def read(board, cmd):
        if len(probes) >= limit:
            raise RuntimeError('Too many callbacks')
        probes.append((cmd, board.copy()))
        return env.reply(actual, cmd, board)

    tick = process_time_ns()
    used, pending = repair._collect(world, req, read, limit)
    elapsed = process_time_ns()-tick
    gained = world.status()['measured']-(1152-req.decision.unmeasured)
    if used != len(probes) or gained != 144*used:
        raise RuntimeError('Missing or repeated evidence')
    return book.dumps(), probes, pending, elapsed


def _score(case, raw, probes, outcome, *, baseline=False):
    initial, actual, boards, req, _ = case
    restored = spectrum.Memory.loads(raw)
    world = restored.world('target')
    prior = req.decision.model
    if restored.dumps() != raw or (not probes and raw != initial):
        raise RuntimeError('Bad reload or invented observation')
    if outcome.observed != len(probes):
        raise RuntimeError('Observation accounting')
    known, values = world.observations()
    if ((values ^ actual) & known).any():
        raise RuntimeError('Direct evidence is wrong')
    wrong_prior = prior is not None and not np.array_equal(prior.links, actual)
    changed = False if baseline else outcome.replaced
    if changed:
        if not np.array_equal(world.resolve().links, actual):
            raise RuntimeError('Incorrect direct replacement')
        # A fully repaired rule can now be independently exported after reload.
        if not world.export_rule() or not world.status()['conflicts'][prior.rule_id]:
            raise RuntimeError('Expected retained rejection')
    work = outcome.work
    limit = 17920 if req.decision.action == 'ask' else 32864
    if work['packed']+work['projected'] > limit:
        raise RuntimeError('Retry work exceeded allowance')
    row = dict(boards=boards+len(probes), observed=len(probes), bytes=len(raw),
               prior_bad=wrong_prior, rejected=bool(prior is not None and prior.rule_id and
                   world.status()['conflicts'][prior.rule_id]), replaced=changed,
               false_replacement=changed and not wrong_prior,
               conditional=bool(world.status()['conditional']),
               work=work, commands=None, forecast_errors=None, predicted_errors=None,
               endpoint_errors=None, certified=outcome.certified, exact=False)
    if not baseline:
        row.update(conflicts=outcome.conflicts, pending=outcome.pending is not None)
    plan = outcome.plan
    if plan is not None:
        if len(plan.commands) != 32 or any(c not in (0, 1) for c in plan.commands):
            raise RuntimeError('Invalid commands')
        if not baseline:
            path = world.resolve(allow_transfer=True).forecast(req.start, plan.commands)
            if not np.array_equal(path, outcome.forecast):
                raise RuntimeError('Forecast changed after restart')
        executed = demo._replay(actual, req.start, plan.commands)
        errors = int((outcome.forecast != executed).sum())
        if errors and outcome.certified:
            raise RuntimeError('False certificate')
        if not np.array_equal(plan.end, outcome.forecast[-1]) or plan.distance != (
                plan.end != req.goal).sum():
            raise RuntimeError('Stale prediction')
        row.update(commands=''.join(map(str, plan.commands)), forecast_errors=errors,
                   predicted_errors=plan.distance, exact=np.array_equal(executed[-1], req.goal),
                   endpoint_errors=int((executed[-1] != req.goal).sum()))
    return row


def _finish(case, collected):
    raw, probes, pending, elapsed = collected
    req = case[3]
    book = spectrum.Memory.loads(raw)
    tick = process_time_ns()
    outcome = repair._finish(book.world('target'), req, len(probes), pending)
    cpu = process_time_ns()-tick + elapsed + case[4]
    if book.dumps() != raw:
        raise RuntimeError('Planning changed the evidence')
    return _score(case, raw, probes, outcome), cpu


def _baseline(case):
    raw, actual, _, req, _ = case
    book = spectrum.Memory.loads(raw)
    probes = []

    def read(x, b):
        if probes:
            raise RuntimeError('Original policy asked twice')
        probes.append((b, x.copy()))
        return env.reply(actual, b, x)

    tick = process_time_ns()
    answer = book.world('target').pursue(req.start, req.goal, 32, read,
                                         reachable=True, allow_exception=True)
    elapsed = process_time_ns()-tick
    if (answer.decision.action != req.decision.action or
            len(probes) != int(req.decision.action == 'ask')):
        raise RuntimeError('Different initial requests')
    return _score(case, book.dumps(), probes, answer, baseline=True), elapsed


def _run(item):
    case, collected = item
    pooled = _finish(case, collected)
    # Identical evidence and plan can be shared. Charge both the same CPU.
    local = pooled if collected[2] is None else _finish(case, _collect(case, 3))
    baseline = _baseline(case)
    return dict(adaptive=baseline, pooled=pooled, local=local)


def summarize(rows):
    summary = {}
    for arm in ARMS:
        data = [r[arm] for r in rows]
        plans = [r for r in data if r['commands'] is not None]
        hits = [r for r in plans if r['exact']]
        summary[arm] = dict(
            hits=len(hits), predicted_hits=sum(p['predicted_errors'] == 0 for p in hits),
            correct_paths_to_goal=sum(p['forecast_errors'] == 0 for p in hits),
            wrong_paths=sum(p['forecast_errors'] > 0 for p in plans),
            wrong_cells=sum(p['forecast_errors'] for p in plans),
            false_hits=sum(p['predicted_errors'] == 0 and not p['exact'] for p in plans),
            certified=sum(p['certified'] for p in plans),
            abstained=len(data)-len(plans), resets=sum(p['observed'] for p in data),
            boards=sum(p['boards'] for p in data), max_bytes=max(p['bytes'] for p in data),
            bad_prior=sum(p['prior_bad'] for p in data),
            rejected=sum(p['rejected'] for p in data),
            replaced=sum(p['replaced'] for p in data),
            false_replacements=sum(p['false_replacement'] for p in data),
            gains=[r['seed'] for r in rows if r[arm]['exact'] and not r['adaptive']['exact']],
            losses=[r['seed'] for r in rows if r['adaptive']['exact'] and not r[arm]['exact']])
    return summary


def run(split, workers):
    tasks = [(ROOTS[split]+i, env.KINDS[i % len(env.KINDS)]) for i in range(60)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        cases = list(pool.map(_prepare, tasks))
        # The planner gets priorities and the count of its own requests. It
        # cannot see simulator outcomes, task IDs, the seed or the condition.
        requests = [case[3] for case in cases]
        budget = sum(req.decision.action == 'ask' for req in requests)

        def collect(i, limit):
            result = _collect(cases[i], limit)
            return len(result[1]), result

        collected = repair._allocate(requests, collect, budget)
        remaining = budget-sum(len(c[1]) for c in collected)
        print(split, 'resets available', budget, 'unused', remaining, flush=True)
        runs = list(pool.map(_run, zip(cases, collected, strict=True)))
    rows, timing = [], []
    for (seed, kind), case, run in zip(tasks, cases, runs, strict=True):
        if split == 'original':
            prior = json.loads((PRIOR/(kind+'.json')).read_text())
            old = next(r['plans']['adaptive'] for r in prior if r['seed'] == seed)
            row = run['adaptive'][0]
            for key in ('commands', 'forecast_errors', 'endpoint_errors', 'predicted_errors',
                        'exact', 'observed', 'certified', 'boards', 'work'):
                if row[key] != old[key]:
                    raise RuntimeError(f'Baseline changed at {seed}, {key}')
        req = case[3]
        rows.append(dict(seed=seed, kind=kind, reason=req.decision.reason,
                         candidates=req.candidates, initial_bytes=len(case[0]),
                         **{arm: run[arm][0] for arm in ARMS}))
        timing.append(dict(seed=seed, **{arm: run[arm][1] for arm in ARMS}))
    stats = {kind: summarize([r for r in rows if r['kind'] == kind]) for kind in env.KINDS}
    stats['overall'] = summarize(rows)
    if stats['overall']['pooled']['resets'] != budget:
        raise RuntimeError('Budget mismatch')
    costs = dict(python=platform.python_version(), numpy=np.__version__, workers=workers,
                 cpu_ns=timing, totals_ns={k: sum(t[k] for t in timing) for k in ARMS})
    return rows, stats, costs


def record(path, data, audit):
    if audit:
        if json.loads(path.read_bytes()) != data:
            raise RuntimeError('Replay mismatch in '+str(path))
        return
    with path.open('x') as stream:
        json.dump(data, stream, sort_keys=True, separators=(',', ':'))
        stream.write('\n')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('split', choices=ROOTS)
    cli.add_argument('output', type=Path)
    cli.add_argument('--workers', type=int, default=3, choices=(1, 2, 3))
    cli.add_argument('--audit', action='store_true')
    args = cli.parse_args()
    rows, stats, costs = run(args.split, args.workers)
    if not args.audit:
        args.output.mkdir(exist_ok=True, parents=True)
        record(args.output/(args.split+'-cpu.json'), costs, False)
    for arm in ARMS:
        data = [{k: v for k, v in row.items() if k not in ARMS or k == arm} for row in rows]
        record(args.output/(args.split+'-'+arm+'.json'), data, args.audit)
    record(args.output/(args.split+'.json'), stats, args.audit)
    print(json.dumps(stats['overall'], indent=2))
