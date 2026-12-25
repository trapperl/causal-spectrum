"""136. Learn the cost of changing decoders and of skipping a measurement."""
from hashlib import sha256

import numpy as np

import adapt134
import bridge131
import decide136 as d
import motion129 as motion
import read130
import spread133
import study130
import trees136 as trees
import world136 as world


CONTROLS = ('original', 'count', 'fallback', 'before')
ARMS = CONTROLS+('selector', 'basic', 'free', 'budget')
QUOTA = 24


def fit(rows):
    """Labels are paired errors on training futures. World type is never a feature."""
    if not rows:
        raise ValueError('Missing training examples')
    public, full = rows[0]['names']
    if any(r['names'] != (public, full) for r in rows):
        raise ValueError('Feature schema mismatch')
    def join(k):
        return np.concatenate([r[k] for r in rows])
    x, z, y = join('x'), join('z'), join('errors')
    different, available = join('distinct'), join('unlocked')
    if not (different.any() and available.any()):
        raise ValueError('No disagreements to train on')
    return dict(public=public, full=full,
                training=dict(worlds=len(y), distinct=int(different.sum()), unlocked=int(available.sum()),
                              errors=y.sum(0).tolist(),
                              digest=sha256(b''.join(r['digest'] for r in rows)).hexdigest()),
                selector=trees.fit(x[different], (y[:, 2]-y[:, 0])[different]),
                basic=trees.fit(x[different, :len(public)], (y[:, 2]-y[:, 0])[different]),
                free=trees.fit(x[available], (y[:, 1]-y[:, 0])[available]),
                ask=trees.fit(z, y[:, 3]-y[:, 2]))


def ask(model, before, reference=False):
    """Allocate 24 fifth boards within a cohort of 32, before seeing any reply."""
    if list(before) != model['public']:
        raise ValueError('Unexpected pre-observation features')
    values = (trees.reference if reference else trees.predict)(model['ask'], d.matrix(before))
    if len(values) != world.BATCH:
        raise ValueError('Expected a 32-world cohort')
    use = np.zeros(len(values), bool)
    use[np.argsort(-values, stable=True)[:QUOTA]] = True
    return use, values


def select(model, f, maps, reference=False):
    """Route only from the observed signs and independent imagined paths."""
    if list(f) != model['full']:
        raise ValueError('Unexpected post-observation features')
    x = d.matrix(f)
    predict = trees.reference if reference else trees.predict
    rows = np.arange(len(x))
    ids, values = [], []
    for name, other in [('selector', 2), ('basic', 2), ('free', 1)]:
        inputs = x[:, :len(model['public'])] if name == 'basic' else x
        score = predict(model[name], inputs)
        change = (score > 0) & (maps[:, 0] != maps[:, other]).any((1, 2, 3))
        ids.append(np.where(change, 0, other))
        values.append(score)
    ids = np.stack(ids, axis=1)
    return maps[rows[:, None], ids], ids, np.stack(values, axis=1)


def question(e, proxies, k, x, table, reference):
    if reference:
        import study134
        cmds, panels = study134.choose(k, x, table, proxies, reference=True)[:2]
        cmd, panel = cmds[:, 2], panels[:, 2]
    else:
        cmd, panel = adapt134.plan(k, x, table, 'adaptive', proxies)
    lines = np.where(cmd[:, None, None], panel.swapaxes(-1, -2), panel)
    if not read130.legal(lines).all() or (lines.sum(-1) != 6).any():
        raise ValueError('Illegal placement')
    reply = motion.step_np(panel, e.labels, cmd)
    added, obs = study130.observe(panel, reply, cmd)
    if ((added & k).any() or (added.sum((1, 2, 3)) != 144).any()
            or not np.array_equal(obs, added & e.labels)):
        raise ValueError('Faulty reading')
    return cmd, panel, reply, k | added, x | obs


def evaluate(e, proxies, codes, table, model=None, reference=False):
    k0, x0 = study130.calibration(e)
    pre = d.candidates(k0, x0, table, reference)
    before = d.public(k0, x0, pre)
    z = d.matrix(before)
    if model is not None:
        use, value = ask(model, before, reference)

    # The paired controls need all replies. The budget arm is already committed.
    cmd, panel, reply, k, x = question(e, proxies, k0, x0, table, reference)
    post = d.candidates(k, x, table, reference)
    f = d.after(k, x, table, post, before, proxies)
    features = d.matrix(f)
    maps = np.concatenate([post[0], pre[0][:, 2:3]], axis=1)
    distinct = (maps[:, 0] != maps[:, 2]).any((1, 2, 3))
    unlocked = (maps[:, 0] != maps[:, 1]).any((1, 2, 3))
    if model is not None:
        selected, choices, values = select(model, f, maps, reference)
        spend = np.where(use, 2, 3)
        budget = maps[np.arange(len(k)), spend]
        all_maps = np.concatenate((maps, selected, budget[:, None]), axis=1)
        index = np.column_stack([np.broadcast_to(np.arange(4), (len(k), 4)), choices, spend])
    else:
        all_maps = maps

    # Scorer only. Real starts, commands and shape codes never enter either decision.
    if reference:
        scores = spread133.measure_reference(e, all_maps)
    else:
        scores = spread133.measure(e, maps)
        if model is not None:
            scores = {key: val[np.arange(len(k))[:, None], index] for key, val in scores.items()}
    y = scores['errors']
    if model is not None:
        if (not np.array_equal(all_maps, maps[np.arange(len(k))[:, None], index])
                or not np.array_equal(y, y[np.arange(len(k))[:, None], index])
                or use.sum() != QUOTA):
            raise ValueError('Selected map or forecast mismatch')
    out = dict(errors=y, distinct=distinct, unlocked=unlocked, codes=codes,
               links=scores['link_errors'], exact=scores['errors'] == 0)
    if model is None:
        out.update(x=features, z=z, names=(list(before), list(f)))
    else:
        out.update(change=choices[:, 0] == 0, ask=use, value=value, predictions=values,
                   cluster=post[1]['clustered'], eligible=post[1]['eligible'])
    h = sha256()
    bridge131._hash(h, e.labels, e.boards[:, :4], e.bits[:, :4], e.start, e.commands,
                    *proxies, k0, x0, z, cmd, panel, reply, k, x, features, all_maps, scores['curve'],
                    *(out[key] for key in sorted(out) if key not in ('names', 'x', 'z')))
    out['digest'] = h.digest()
    return out
