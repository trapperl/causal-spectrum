"""Post-score sensitivity to 122's two log-bin coefficients. No refitting.

The indicator counts eight strictly lower log losses, so a tie at the
cutoff need not trigger it. Change its common slope and time interaction
together, leaving all other coefficients and the planner untouched.
"""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json

import numpy as np

import scope_retain as study


DEPTHS = (24, 32)
BASES = ('log', 'learned', 'kept')
EDITS = ('without', 'transplant')
INDEX = study.rank.NAMES.index('log_bin')
SLOTS = (2+INDEX, 2+len(study.rank.NAMES)+INDEX)


def _variants(model):
    changed = deepcopy(model)
    for k in ('learned', 'kept'):
        if not changed[k]['temporal'] or len(changed[k]['weights']) != 2+2*len(study.rank.NAMES):
            raise ValueError('Expected both time-dependent rankers')
    for j in SLOTS:
        changed['learned']['weights'][j] = 0.
        changed['kept']['weights'][j] = model['learned']['weights'][j]
    return dict(without=changed['learned'], transplant=changed['kept'])


def _world(w):
    prev = study.previous
    seed, group = w['seed'], w['group']
    graph = prev.design.frozen()
    src, truth, field = prev._setting(seed, group)
    c = prev._calibrate(seed, group, graph, src, truth, field)
    maps, _, _, inquiry, _ = prev._models(
        graph, c, lambda b, x: prev.world.step(x, field, truth[b]))
    routes = maps['safe']
    if (sha256(routes.astype('<i4').tobytes()).hexdigest() != w['routes']
            or study.shared_run.digest([c[3], inquiry]) != w['measurements']):
        raise ValueError('Inferred routes or observations changed')
    start = prev.patches._scenes(seed, 122101, 1)[0]
    word = int(np.random.default_rng([seed, 122102]).integers(1 << 32))
    planner = study.Planner(graph, routes, start, _variants(study.load_model()))
    rows = []
    for depth, t in zip(DEPTHS, w['tasks'][2:], strict=True):
        requested = word >> (32-depth)
        goal = study.old.horizons._execute(start, truth, field, requested, depth)
        if (depth != t['depth'] or requested != t['requested']
                or sha256(start).hexdigest() != t['start'] or sha256(goal).hexdigest() != t['goal']):
            raise ValueError('Different task')
        # Lock both choices before consulting any saved outcomes or executing plans.
        plans = planner.plan(goal, depth, policies=EDITS)
        choices = {k: t['scores'][k]['chosen'] for k in BASES}
        choices.update({k: p.word for k, p in plans.items()})
        errors, outcomes = {}, {}
        for k, choice in choices.items():
            if choice not in outcomes:
                outcomes[choice] = study.old.horizons._execute(start, truth, field, choice, depth)
            actual = outcomes[choice]
            errors[k] = int((actual != goal).sum())
            if k in BASES:
                if t['scores'][k]['error'] != errors[k] or t['scores'][k]['reached'] != (errors[k] == 0):
                    raise ValueError('Saved outcome did not reproduce')
            elif not np.array_equal(actual, plans[k].prediction):
                raise ValueError('Changed ranking gave an incorrect endpoint forecast')
        rows.append(dict(seed=seed, depth=depth, chosen=choices, error=errors))
    return rows


def _summary(rows):
    hits = {k: {i for i, row in enumerate(rows) if row['error'][k] == 0}
            for k in (*BASES, *EDITS)}
    log = hits['log']
    return {k: dict(hits=len(h), gains=len(h-log), losses=len(log-h), protected=len(log | h),
                    against={b: dict(common=len(h & hits[b]), added=len(h-hits[b]),
                                     lost=len(hits[b]-h), common_gains=len((h & hits[b])-log),
                                     new_gains=len(h-hits[b]-log), missing_gains=len(hits[b]-h-log))
                             for b in ('learned', 'kept')})
            for k, h in hits.items()}


def run():
    record = json.loads((study.MODEL.parent/'summary.json').read_bytes())
    r = record['result']
    digest = sha256(study.MODEL.read_bytes()).hexdigest()
    if (record['study'] != 122 or r['pilot'] or r['seed'] != 22200000
            or study.shared_run.digest(r) != record['sha256'] or r['sources']['model.json'] != digest
            or [(w['seed'], w['group']) for w in r['worlds']] !=
            [(r['seed']+i, group) for i, group in enumerate(study.previous.GROUPS*20)]):
        raise ValueError('Expected the intact scored 122 record and fit')
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = [row for pair in pool.map(_world, r['worlds']) for row in pair]
    model = study.load_model()
    return dict(source=record['sha256'], module=digest, indices=SLOTS,
                original={k: [model[k]['weights'][j] for j in SLOTS] for k in ('learned', 'kept')},
                long=_summary(rows), by_depth={str(d): _summary([r for r in rows if r['depth'] == d])
                                              for d in DEPTHS}, rows=rows)


if __name__ == '__main__':
    print(json.dumps(run(), sort_keys=True, separators=(',', ':'), allow_nan=False))
