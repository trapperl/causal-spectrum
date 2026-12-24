"""Post-score diagnosis of the 117 control outside the frozen eligibility rule.

Use signed components on the calibration itself if every open arrival has
at most two possible senders. Keep the scored command fixed and test how
many representatives suffice. No second observation or refit is used.
"""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import scope_groups as study
import scope_parity as parity


def eligible(views, model):
    """Check actual calibration fan-in, counting a fixed sender only once."""
    maxima = []
    for v, targets in zip(views, model.targets, strict=True):
        for x in v.x.reshape(len(v.x), -1):
            a, b = targets[x == 1].T
            count = np.bincount(np.r_[a, b[a != b]], minlength=len(x))
            maxima.append(int(count[x == 0].max(initial=0)))
    return maxima


def propose(views, model, command):
    maxima = eligible(views, model)
    if max(maxima) > 2:
        raise ValueError('Unsupported calibration fan-in')
    slots = np.flatnonzero(model.labels[:, 0] != model.labels[:, 1])
    parts = study.components.partition(model.rows, slots)
    rank, _ = parity.eliminate(model.rows)
    if len(parts)+rank != len(slots):
        raise ValueError('Rank and grouping disagree')
    # The original command is fixed. Use one site per group where possible.
    board, _, stats = study.select._design(parts, model.targets, command, [0]*len(parts))
    if board.gain != len(parts) or not stats['exact']:
        raise ValueError('Did not obtain a complete certificate')
    x = np.zeros((study.N, study.N), 'u1')
    x.flat[list(board.origins)] = 1
    return x, dict(fan_in=maxima, sites=len(slots), rank=rank, bits=len(parts),
                   connected=[list(c) for c in parts if len(c) > 1],
                   command=command, grains=int(x.sum()), guaranteed=board.guarantee,
                   placements=study.prior._packed(x))


def diagnose(record):
    r = record['result']
    if (record['study'] != 117 or r['pilot'] or record['sha256'] != study.shared_run.digest(r)
            or r['digest'] != study.shared_run.digest(r['worlds'])):
        raise ValueError('Expected 117 full record')
    failed = [(r['seed']+i, w) for i, w in enumerate(r['worlds']) if w['status'] != 'ready']
    (seed, w), = failed
    graph = study.design.frozen()
    truth, target = study.prior._setting(seed, w['group'])
    views, offsets, pins, actions, old = study.prior._calibrate(seed, w['group'], graph, truth, target)
    if any(a['calibration'] != b['calibration'] for a, b in zip(actions, w['actions'], strict=True)):
        raise ValueError('Calibration panel changed')
    model, status = study.measure.deduce(views, offsets, pins, old)
    command = w['first']['bit']
    x, info = propose(views, model, command)
    # Separate counterfactual measurement on the simulator. It replaces
    # the old first board in this diagnosis. Never pool the two answers.
    y = study.world.step(x, target, truth[command])
    updated = study._advance(model, command, x, y)
    routes, pending, _, _ = updated.update()
    if pending.any():
        raise ValueError('Proposed board failed to resolve the groups')
    start = study.patches._scenes(seed, 114006, 1)[0]
    cmds = np.random.default_rng([seed, 114007]).integers(2, size=study.world.STEPS, dtype='u1')
    path = study.stencil.forecast(graph, routes, start, cmds)
    if sha256(path).hexdigest() != w['truth']:
        raise ValueError('Counterfactual forecasts disagree')
    actual = np.array([study.design.indices(t, target) for t in truth])
    if (routes != actual).any():
        raise ValueError('Counterfactual links disagree')
    return dict(seed=seed, frozen_status=w['status'], original_grains=w['first']['grains'],
                correct_links=int(routes.size), exact_paths=2,
                answer=study.grid._hash(x, y), **info)


if __name__ == '__main__':
    path = Path(__file__).resolve().parents[1]/'results/117-groups/summary.json'
    print(json.dumps(diagnose(json.loads(path.read_bytes())), sort_keys=True))

