"""114. Recognize an unseen direction and choose one source observation."""
from hashlib import sha256
from pathlib import Path

import numpy as np

import extend_inputs as grid
import next_hidden
import scope_buckets as buckets
import scope_design as design
import scope_patches as patches
import scope_questions as questions
import scope_stencil as stencil
import shared_run
import stencil_world as world


N = world.N
SIDES = (1, 2, 4, 0)  # zero denotes the ordinary source, a negative control
METHODS = ('active', 'random', 'fixed', 'passive', 'pooled', 'supplied')


def _check(ok):
    if not ok:
        raise ValueError('Invalid inquiry evidence')


def _sources():
    return {**buckets._sources(), **{m.__name__: sha256(Path(m.__file__).read_bytes()).hexdigest()
                                    for m in (buckets, questions)}}


def source_field(seed, side):
    field = patches._field(seed)
    if side:
        field[field == 2] = 0
        y, x = np.random.default_rng([seed, 114001]).integers(N, size=2)
        r = np.arange(side)
        field[(y+r[:, None]) % N, (x+r) % N] = 2
    return field


def _pairs(offsets):
    return [list(d) for d in offsets]


def _update(known, answer):
    return known if answer is None else tuple(sorted(set(known) | {answer}))


def learn(x, y, observe, rng):
    """The two single-grain choices are locked before either answer arrives."""
    initial = tuple(sorted(stencil.discover(x, y, (len(x),))[len(x)]))
    possible = questions.candidates(x, y)
    occupied = (x == 1).any(0).ravel()
    passive, pooled, choice = questions.choose(possible, occupied, rng)
    _check(set(initial) <= set(passive))
    answer = questions.ask(choice['site'], observe)
    random_answer = questions.ask(choice['random_site'], observe)
    found = dict(active=_update(passive, answer), random=_update(passive, random_answer),
                 fixed=initial, passive=passive, pooled=_update(passive, pooled))
    record = dict(input=grid._hash(x, y), initial=_pairs(initial), passive=_pairs(passive),
                  **choice, answer=None if answer is None else list(answer),
                  random_answer=None if random_answer is None else list(random_answer),
                  pooled=None if pooled is None else list(pooled))
    return found, record


def _map(graph, bit, offsets, observe):
    x = questions.four_boards(offsets)
    _check(x.shape == (4, N, N) and (x.sum(0) == 1).all() and x.sum((1, 2)).min() > 0)
    y = observe(x)
    idx, accepted = questions.decode(graph, bit, offsets, x, y)
    return idx, accepted, grid._hash(x, y)


def _trial(seed, side, graph):
    truth = world.draw(seed)
    source = source_field(seed, side)
    target = patches._field(seed+50000)
    actions, routes, calibration, evidence = [], [[] for _ in METHODS], [], []
    for bit, offsets in enumerate(truth):
        def source_step(x):
            return world.step(x, source, offsets)
        def target_step(x):
            return world.step(x, target, offsets)
        x = patches._scenes(seed, 114002+bit, 8)
        found, a = learn(x, source_step(x), source_step,
                         np.random.default_rng([seed, 114004+bit]))
        # Only the final diagnostic receives the unordered true directions.
        found['supplied'] = tuple(sorted(offsets))
        maps = [_map(graph, bit, found[k], target_step) for k in METHODS]
        for route, (idx, _, digest) in zip(routes, maps, strict=True):
            route.append(idx)
            calibration.append(digest)
        actions.append(a)
        evidence.append((found, maps))

    start = patches._scenes(seed, 114006, 1)[0]
    cmds = np.random.default_rng([seed, 114007]).integers(2, size=world.STEPS, dtype='u1')
    paths = [stencil.forecast(graph, route, start, cmds) for route in routes]
    # Reveal the true routes to measurement only after every forecast is locked.
    mistakes = np.zeros(len(METHODS), dtype='i8')
    for a, offsets, (found, maps) in zip(actions, truth, evidence, strict=True):
        known = design.indices(offsets, target)
        wrong = np.stack([idx != known for idx, _, _ in maps])
        accepted = np.stack([mask for _, mask, _ in maps])
        mistakes += wrong.sum(1)
        a.update(truth=_pairs(offsets),
                 missing=[len(set(offsets)-set(found[k])) for k in METHODS],
                 extra=[len(set(found[k])-set(offsets)) for k in METHODS],
                 accepted=accepted.sum(1).tolist(), false_accepts=(accepted & wrong).sum(1).tolist())
    return dict(side=side, actions=actions, source_rare=int((source == 2).sum()),
                target_rare=int((target == 2).sum()), calibration=shared_run.digest(calibration),
                inputs=grid._hash(start, cmds), maps=grid._hash(np.asarray(routes, dtype='<i4')),
                mistakes=mistakes.tolist(), **world.score(target, truth, start, cmds, paths))


def _stats(worlds):
    stats = design.summarize(worlds, METHODS)
    n = len(worlds)
    actions = [a for w in worlds for a in w['actions']]
    missing, extra, accepted, false = [np.asarray([a[k] for a in actions])
                                       for k in ('missing', 'extra', 'accepted', 'false_accepts')]
    hits = (missing == 0) & (extra == 0)
    alarm = np.array([a['site'] is not None for a in actions])
    random = np.array([a['random_site'] is not None for a in actions])
    absent = missing[:, METHODS.index('passive')] > 0
    _check((alarm == random).all() and (false <= accepted).all() and accepted.max() <= N*N)
    stats['worlds'] = n
    stats['detector'] = dict(missing_sets=int(absent.sum()), alarms=int(alarm.sum()),
                             caught=int((absent & alarm).sum()),
                             silent=int((absent & ~alarm).sum()),
                             false_alarms=int((~absent & alarm).sum()),
                             novel=sum(a['answer'] not in a['passive'] for a in actions
                                       if a['site'] is not None),
                             random_novel=sum(a['random_answer'] not in a['passive'] for a in actions
                                              if a['random_site'] is not None))
    views = {}
    errors = np.asarray([w['errors'] for w in worlds])
    for i, name in enumerate(METHODS):
        score = stats['scores'][name]
        queries = int(alarm.sum()) if name in ('active', 'random') else 0
        kept, wrong = int(accepted[:, i].sum()), int(false[:, i].sum())
        score.update(sets=int(hits[:, i].sum()), missing=int(missing[:, i].sum()),
                     spurious=int(extra[:, i].sum()), accepted=kept, false_accepts=wrong,
                     coverage=kept/stats['links'], false_rate=wrong/kept if kept else None,
                     queries=queries, transitions=24*n+queries)
        views[name] = dict(recovery=hits[:, i].reshape(n, 2).mean(1),
                           paths=(errors[:, i] == 0).mean(1),
                           fewer_false=-false[:, i].reshape(n, 2).sum(1)/(2*N*N))
        if i:
            stats['paired'][name].update({k: next_hidden._paired(v-views[name][k])
                                          for k, v in views['active'].items()})
    return stats


def _decision(rare, control):
    n = rare['worlds']
    main = rare['scores']['active']
    detector = rare['detector']
    negative = control['detector']
    decision = dict(
        exposure=detector['missing_sets'] >= n and rare['activity'] >= .05
                 and min(rare['crossings'], rare['collisions']) >= 50*n,
        budget=main['queries'] == rare['scores']['random']['queries'] <= 2*n,
        detection=detector['caught'] >= .80*detector['missing_sets']
                  and detector['false_alarms'] == 0 and detector['novel'] == detector['alarms'],
        control=negative['missing_sets'] == negative['alarms'] == 0,
        coverage=main['coverage'] >= .90 and main['spurious'] == 0,
        recovery=main['sets'] >= .90*2*n,
        forecast=main['exact_paths'] >= .75*2*n and min(main[k] for k in patches.METRICS) >= .80,
        advantage=all(rare['paired'][name][key]['supported']
                      for name in ('fixed', 'passive', 'random')
                      for key in ('recovery', 'paths', 'fewer_false')),
        diagnostic=rare['scores']['supplied']['incorrect_links'] == 0
                   and rare['scores']['supplied']['exact_paths'] == 2*n)
    decision['passed'] = all(decision.values())
    return decision


def run(seed, pilot=False):
    graph = design.frozen()
    worlds = [_trial(seed+i, SIDES[i % len(SIDES)], graph) for i in range(8 if pilot else 96)]
    rare = _stats([w for w in worlds if w['side']])
    groups = {str(side**2) if side else 'balanced': _stats([w for w in worlds if w['side'] == side])
              for side in SIDES}
    return dict(seed=seed, pilot=pilot, sources=_sources(), methods=list(METHODS),
                worlds=worlds, digest=shared_run.digest(worlds), rare=rare, by_area=groups,
                decision=_decision(rare, groups['balanced']))


def verify(r):
    _check(r == run(r['seed'], r['pilot']))
