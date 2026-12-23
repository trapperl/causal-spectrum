"""Experiment 005. Paired sequences of spreadsheet tasks and a button remap."""
from collections import Counter
import math
from time import perf_counter
import numpy as np

from night_experiment import fingerprint, _merge
from sheet_learner import empty, match, solve, practice, BATCH, CELLS
from sheet_search import search, PROGRAMS
from sheet_world import BUTTONS, ROWS, TASKS, execute, make, read


def probe_api(wiring):
    """Record exactly which primitive responses crossed the sandbox boundary."""
    log = []
    def ask(book, b, x, y):
        result = read(wiring[book], b, x, y)
        log.append(np.column_stack((book, b, x, y, result)))
        return result
    return ask, log


def play(prior, rows, goal, order, ask, planner, policy):
    """One goal with no access to the world beyond the chosen cell edits."""
    if policy in ('fresh', 'random'):
        table = empty(len(prior))
    elif policy == 'blind':
        # Force the best old plan, even if the old library is incomplete.
        # Mixing old and new observations could invent a nonexistent button.
        program, stats = planner(prior, rows, goal)
        return dict(program=program, paid=np.zeros(len(prior), np.int64),
                    ties=stats[:, 2], searches=np.ones(len(prior), np.int64)), prior
    elif policy in ('carry', 'practice', 'random_practice'):
        table = prior
    elif policy in ('recognize', 'fixed'):
        table, align_cost = match(prior, ask, policy == 'recognize')
    else:
        raise ValueError('Unknown policy')
    decision, updated = solve(table, rows, goal, order, ask, planner, policy != 'random')
    if policy in ('recognize', 'fixed'):
        decision['paid'] += align_cost
    return decision, updated


def audit(wiring, target, demo, decision):
    """Measure real recalculated behavior after all choices for this goal."""
    output = execute(wiring, decision['program'])
    errors = output != target
    demo_errors = np.take_along_axis(errors, demo, axis=1).sum(axis=1)
    other_errors = errors.sum(axis=1) - demo_errors
    exact = (demo_errors+other_errors) == 0
    paid = decision['paid']
    return dict(n=len(exact), solved=int(exact.sum()), edits=int(paid.sum()),
                quick=int((exact & (paid <= 24)).sum()), free=int((exact & (paid == 0)).sum()),
                example_failures=int((demo_errors > 0).sum()),
                overfit=int(((demo_errors == 0) & ~exact).sum()),
                heldout_errors=int(other_errors.sum()),
                ties=int((decision['ties'] > 1).sum()),
                searches=int(decision['searches'].sum()))


def block(base, books, torch=None, verify=False, guard=lambda:None):
    guard()
    started = perf_counter()
    world = make(base, books)
    wiring = world['wiring']
    order = np.random.default_rng([89101, base, 0]).permuted(
        np.broadcast_to(np.arange(CELLS), (TASKS, books, CELLS)), axis=2)
    # Stress replay of the same last problem with a different layout in each
    # book. A nonzero cyclic shift moves all buttons. The learner gets no shift.
    shift = np.random.default_rng([89101, base, 1]).integers(1, BUTTONS, (books, 1))
    changed = np.take_along_axis(wiring, (np.arange(BUTTONS)+shift) % BUTTONS, 1)
    trace, totals, prior = [], {}, empty(books)
    limited = dict(practice=empty(books), random_practice=empty(books))
    decisions = 0
    times = dict(setup=perf_counter()-started, stable=0., remapped=0.)

    def planner(table, rows, goal):
        nonlocal decisions
        decisions += len(rows)
        return search(table, rows, goal, torch, verify)

    for t in range(TASKS):
        demo = world['demos'][:, t]
        rows = ROWS[demo]
        target = world['targets'][:, t]
        goal = np.take_along_axis(target, demo, axis=1)
        panels = [('stable', wiring, ('fresh', 'carry', 'random', *limited))]
        if t == TASKS-1:
            panels.append(('remapped', changed, ('fresh', 'blind', 'recognize', 'fixed')))
        for panel, layout, policies in panels:
            then = perf_counter()
            scores = {}
            for method in policies:
                guard()
                ask, log = probe_api(layout)
                memory = limited.get(method, prior)
                decision, after = play(memory, rows, goal, order[t], ask, planner, method)
                # Check for free readings or charging the same test twice.
                calls = np.vstack(log) if log else np.zeros((0, 5), dtype=np.int64)
                count = np.bincount(calls[:, 0], minlength=books)
                key = calls[:, 0]*CELLS+16*calls[:, 1]+4*calls[:, 2]+calls[:, 3]
                if len(np.unique(key)) != len(key) or not np.array_equal(count, decision['paid']):
                    raise AssertionError('Incorrect sandbox charge')
                scores[method] = audit(layout, target, demo, decision)
                if method != 'blind' and scores[method]['example_failures']:
                    raise AssertionError('Claimed fit does not reproduce examples')
                if method == 'carry':
                    next_prior = after
                trace.append(fingerprint([calls.tolist(), decision['program'].tolist(),
                                          decision['ties'].tolist()]))
            if panel == 'stable':
                if not t and any(trace[0] != trace[j] for j in (1, 3, 4)):
                    raise AssertionError('First task must start identically')
                if t < TASKS-1:
                    for method, previous in limited.items():
                        ask, log = probe_api(layout)
                        learned = practice(previous, rows, goal, order[t], ask, planner,
                                           method == 'practice')
                        if (len(log) != 1 or len(log[0]) != books*BATCH or
                                not ((learned != previous).sum(axis=(1,2,3)) == BATCH).all()):
                            raise AssertionError('Practice budgets differ')
                        limited[method] = learned
                        trace.append(fingerprint(log[0].tolist()))
                _merge(totals, {f'goal_{t+1}':scores, 'all':scores})
                if t:
                    _merge(totals, {'later':scores})
            else:
                _merge(totals, {'remapped':scores})
            times[panel] += perf_counter()-then
        # Only observed button responses persist. The alternate layout never
        # sees the original eighth solution or any of the audit outcomes.
        prior = next_prior
    record = dict(base=base, books=books, comparisons=3*decisions,
                  plans=decisions*PROGRAMS, trace=fingerprint(trace), totals=totals)
    return record, times


def blank():
    return dict(completed=0, totals={}, paired={}, signatures=[], plans=0)


def accumulate(progress, record):
    progress['completed'] += 1
    progress['plans'] += record['plans']
    progress['signatures'].append(fingerprint(record))
    _merge(progress['totals'], record['totals'])
    for group, arms in record['totals'].items():
        pairs = ([('recognize', k) for k in ('fresh', 'blind', 'fixed')]
                 if group == 'remapped' else
                 [('carry', 'fresh'), ('fresh', 'random'), ('practice', 'fresh'),
                  ('practice', 'random_practice')])
        for primary, alternate in pairs:
            winner, other = arms[primary], arms[alternate]
            if other['n'] != winner['n']:
                raise ValueError('Unpaired counts')
            row = progress['paired'].setdefault(group+'/'+primary+'-'+alternate, {})
            for metric in ('solved', 'quick', 'edits'):
                gain = winner[metric]-other[metric]
                if metric == 'edits':
                    gain = -gain
                row.setdefault(metric, Counter()).update(n=winner['n'], total=gain,
                    squares=gain*gain, wins=int(gain>0), ties=int(gain==0), blocks=1)


def paired(v):
    n = v['blocks']
    se = None
    if n > 1:
        # Equally sized independent blocks, with each complete learner history
        # contained in one block. Retain all within-book correlations.
        se = round(math.sqrt((n*v['squares']-v['total']**2)/(n-1))/v['n'], 8)
    return dict(gain=round(v['total']/v['n'], 8), se=se, wins=v['wins'], ties=v['ties'],
                blocks=n)


def rates(v):
    n = v['n']
    return dict(exact=round(v['solved']/n, 7), exact_by_24=round(v['quick']/n, 7),
                mean_edits=round(v['edits']/n, 6), zero_edit_exact=round(v['free']/n, 7),
                heldout_accuracy=round(1-v['heldout_errors']/(48*n), 7),
                mean_searches=round(v['searches']/n, 6))


def summarize(progress):
    return dict(completed=progress['completed'], digest=fingerprint(progress['signatures']),
                plans=progress['plans'], totals=progress['totals'],
                rates={g:{m:rates(v) for m,v in a.items()} for g,a in progress['totals'].items()},
                paired={g:{m:paired(v) for m,v in a.items()} for g,a in progress['paired'].items()})
