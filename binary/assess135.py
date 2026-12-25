"""135. World-paired effects, matched location experiment and frozen decision."""
from hashlib import sha256

import numpy as np

from study130 import paired
from except135 import ARMS
import world135 as world


def merge(rows, pos):
    return {key: np.concatenate([r[pos][key] for r in rows]) for key in rows[0][pos]}


def _summary(scores, info):
    y = scores['errors']
    n = len(y)
    q = dict(worlds=n)
    for k in ('pairs', 'minority', 'eligible', 'clustered', 'use_count', 'use_local',
              'near_sites', 'observed_before', 'observed_after', 'pre_conflict', 'constant'):
        if k in info:
            q[k] = int(info[k].sum())
    q['totals'] = {}
    for j, name in enumerate(ARMS):
        d = {k: int(scores[k][:, j].sum()) for k in ('link_errors', 'errors', 'relation_errors',
             'exception_errors', 'changes') if k in scores}
        d.update(paths=int((y[:, j] == 0).sum()), mean_errors=d['errors']/n,
                 exact_maps=int((scores['link_errors'][:, j] == 0).sum()),
                 changed_maps=int((scores['changes'][:, j] > 0).sum()))
        q['totals'][name] = d
    if n >= 2:
        q['vs'] = {}
        for j, name in enumerate(ARMS):
            if name == 'spatial':
                continue
            effect = paired(y[:, j]-y[:, 3])
            total = q['totals'][name]['errors']
            effect['relative'] = effect['total']/total if total else None
            q['vs'][name] = effect
        q['paths_vs_original'] = paired((y[:, 3] == 0).astype(int)-(y[:, 0] == 0))
    return q


def summarize(rows, stream):
    if stream not in world.BATCHES or len(rows) != world.BATCHES[stream]:
        raise ValueError('Missing study batches')
    scores, info = merge(rows, 0), merge(rows, 1)
    n = world.BATCHES[stream]*world.BATCH
    for k, x in scores.items():
        shape = (n, len(ARMS), 16) if k == 'curve' else (n, len(ARMS))
        if x.shape != shape or x.dtype.kind != 'i' or (x < 0).any():
            raise ValueError('Invalid scores '+k)
    if any(x.shape != (n,) for x in info.values()):
        raise ValueError('Invalid evidence')
    curve = scores['curve']
    w, m = info['pairs'], info['minority']
    eligible = (w >= 16) & (m > 0) & (8*m <= w)
    use_local = eligible & info['clustered']
    route = np.where(eligible, 1+use_local.astype(int), 0)
    if (not np.array_equal(eligible, info['eligible'])
            or not np.array_equal(use_local, info['use_local'])
            or not np.array_equal(eligible & ~use_local, info['use_count'])
            or (info['constant'] & (m != 0)).any()
            or (info['pre_conflict'] & (m == 0)).any()
            or (scores['changes'][~eligible] != 0).any()
            or (curve % 2).any() or (curve > 288).any()
            or not np.array_equal(curve.sum(-1), scores['errors'])
            or any(not np.array_equal(x[:, 3], x[np.arange(n), route]) for x in scores.values())):
        raise ValueError('Inconsistent inference or scores')
    q = _summary(scores, info)
    q['digest'] = sha256(b''.join(r[2] for r in rows)).hexdigest()
    q['curves'] = {k: curve[:, j].sum(0).tolist() for j, k in enumerate(ARMS)}
    q['groups'] = {}
    groups = {}
    if stream in ('pilot', 'familiar'):
        groups = dict(global_pair=info['constant'], regional=~info['constant'])
    if stream in ('spot', 'single'):
        before, after = info['observed_before'], info['observed_after']
        if (before > after).any() or (after > 1).any() or not np.array_equal(after, m):
            raise ValueError('Invalid single-site subgroup')
        groups = dict(early=before > 0, revealed=after > before, hidden=after == 0)
    for name, sel in groups.items():
        if sel.any():
            q['groups'][name] = _summary(*({k: x[sel] for k, x in block.items()}
                                          for block in (scores, info)))
    return q


def matched(scattered, patch):
    """Pair by the base field, sign, initial boards, proxy draws and private future."""
    if not scattered or [r[3] for r in scattered] != [r[3] for r in patch]:
        raise ValueError('Broken matched streams')
    a, b = (merge(rows, 0)['errors'] for rows in (scattered, patch))
    x, y = (merge(rows, 1)['use_local'].astype(int) for rows in (scattered, patch))
    # Extra value of neighborhood over count when the same number of
    # exceptions forms one patch rather than a uniform subset.
    return dict(local_rate_gap=paired(y-x),
                interaction=paired((b[:, 1]-b[:, 2])-(a[:, 1]-a[:, 2])),
                local_only_patch=int(((x == 0) & (y == 1)).sum()),
                digest=sha256(b''.join(r[3] for r in scattered)).hexdigest())


def decision(test, pilot=False):
    keys = world.PILOT if pilot else world.FINAL
    if set(test) != set(keys) or any(test[k]['worlds'] != world.BATCHES[k]*world.BATCH for k in keys):
        raise ValueError('Incomplete study')
    familiar, transfer, single, scattered, patch = (test[k] for k in keys)
    def retained(q):
        # Fixed sample guard allowing at most 1% higher aggregate errors.
        return 100*q['totals']['spatial']['errors'] <= 101*q['totals']['original']['errors']
    checks = dict(single_vs_original=single['vs']['original']['supported'],
                  scattered_vs_original=scattered['vs']['original']['supported'],
                  scattered_vs_neighborhood=scattered['vs']['neighborhood']['supported'],
                  patch_vs_count=patch['vs']['count']['supported'],
                  retain_familiar=retained(familiar), retain_transfer=retained(transfer),
                  retain_patch=retained(patch))
    return dict(checks=checks, passed=all(checks.values()))
