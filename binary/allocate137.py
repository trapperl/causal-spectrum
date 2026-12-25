"""137. Commit all fifth-board spending before any new reading."""
from hashlib import sha256

import numpy as np

import adapt134
import bridge131
import decide136
import influence133
import motion129 as motion
import read130
import spread133
import study130
import study134
import study136
import table130
import world136 as w

N = w.BATCH
QUOTAS = (8, 16, 24)
RULES = ('learned', 'uncertainty', 'disagreement', 'influence',
         'panel_uncertainty', 'panel_disagreement', 'panel_influence')
FAMILIES = w.FINAL
PILOT = ('practice', 'stress')
FINAL = FAMILIES+('mixed',)
ROOTS = dict(zip(PILOT+FINAL, (16700137, 16700138, *range(23700000, 23700007)), strict=True))
GROUPS = {name: 4 if name in PILOT else 128 for name in ROOTS}


def inputs(split, index):
    """Fresh instances of the six 136 streams. Mixed cohorts draw a family per row."""
    if split not in ROOTS or not isinstance(index, int) or not 0 <= index < GROUPS[split]:
        raise ValueError('Invalid cohort')
    env, panels, future, sims, families, shapes, positions = (
        np.random.default_rng([ROOTS[split], index, j]) for j in range(7))
    if split in ('mixed', 'practice'):
        codes = families.integers(len(FAMILIES), size=N)
    else:
        codes = np.full(N, FAMILIES.index('novel' if split == 'stress' else split))
    labels = np.empty((N, w.N, w.N, 2), bool)
    for code in np.unique(codes):
        kind = FAMILIES[code]
        rows = codes == code
        size = int(rows.sum())
        if kind in ('familiar', 'transfer'):
            labels[rows] = w.world._hidden(env, size, kind == 'transfer')
            continue
        base = w.world._smooth(env, size)
        flip = env.integers(2, size=(size, 1, 1)).astype(bool)
        if kind == 'novel':
            subtype = shapes.integers(3, size=size)
            mask = np.empty_like(base)
            for j, name in enumerate(('band', 'four', 'irregular')):
                count = int((subtype == j).sum())
                if count:
                    mask[subtype == j] = w._mask(name, positions, count, False)
        else:
            mask = w._mask(kind, positions, size, False)
        labels[rows] = np.stack((base, base ^ flip ^ mask), axis=-1)
    episode = w.world.Episode(labels, *w.world._boards(panels, N),
                              *w.world._forecasts(future, (N,)))
    return episode, w.world._forecasts(sims, (N, w.PROXIES)), codes


def allocate(scores, reference=False):
    """Stable ties by cohort row. Return [quota, rule, world] and cutoff tie flags."""
    scores = np.asarray(scores)
    if scores.ndim != 2 or scores.shape[1] != N or scores.dtype != np.int64:
        raise ValueError('Expected int64 scores, one row per rule')
    if reference:
        order = np.array([sorted(range(N), key=lambda i: -int(row[i])) for row in scores])
    else:
        order = np.argsort(-scores, axis=1, stable=True)
    sorted_scores = np.take_along_axis(scores, order, axis=1)
    masks, ties = [], []
    for k in QUOTAS:
        mask = np.zeros_like(scores, bool)
        np.put_along_axis(mask, order[:, :k], True, axis=1)
        masks.append(mask)
        ties.append(sorted_scores[:, k-1] == sorted_scores[:, k])
    return np.stack(masks), np.stack(ties)


def plan(k, x, proxies, table, model, reference=False):
    """Only calibration, public weights and independent proxy paths are available."""
    pre = decide136.candidates(k, x, table, reference)
    before = decide136.public(k, x, pre)
    old, learned = study136.ask(model, before, reference)
    if reference:
        cmds, boards = study134.choose(k, x, table, proxies, reference=True)[:2]
        cmd, board = cmds[:, 2], boards[:, 2]
    else:
        cmd, board = adapt134.plan(k, x, table, 'adaptive', proxies)
    placed = motion.observed_np(board, cmd)
    lines = np.where(cmd[:, None, None], board.swapaxes(1, 2), board)
    if ((placed & k).any() or not read130.legal(lines).all()
            or (lines.sum(-1) != 6).any() or (decide136.total(placed) != 144).any()):
        raise ValueError('Invalid new readings')
    q = pre[2]
    direct = table130.lookup(k, x, table)[..., :2]
    # We compare worlds in the same units, even when 134 skipped simulation.
    temporal = influence133.signals(pre[0][:, 0], *proxies)[2]
    uncertainty = table130.utility(q)
    disagreement = np.abs(q-direct)
    fields = (uncertainty, disagreement, uncertainty*temporal)
    if reference:
        totals = [np.array([v[j][idx[j]].sum() for j in range(N)])
                  for idx in (~k, placed) for v in fields]
    else:
        totals = [decide136.total(v*idx) for idx in (~k, placed) for v in fields]
    scores = np.stack([learned, *totals])
    use, ties = allocate(scores, reference)
    if not np.array_equal(use[-1, 0], old):
        raise ValueError('The frozen 24-board policy changed')
    return cmd, board, pre[0][:, 2], scores, use, ties


def evaluate(episode, proxies, codes, table, model, reference=False):
    k, x = study130.calibration(episode)
    cmd, board, four, scores, use, ties = plan(k, x, proxies, table, model, reference)
    # Paired evaluation computes both potential outcomes after committing all masks.
    reply = motion.step_np(board, episode.labels, cmd)
    added, obs = study130.observe(board, reply, cmd)
    if not np.array_equal(obs, added & episode.labels):
        raise ValueError('Incorrect measurement')
    five = decide136.candidates(k | added, x | obs, table, reference)[0][:, 2]
    maps = np.stack((four, five), axis=1)
    scorer = spread133.measure_reference if reference else spread133.measure
    result = scorer(episode, maps)
    y = result['errors']
    if reference:
        # Check the entire realized 16/32 learned policy, including unasked rows.
        selected = use[1, 0].astype(int)
        idx = np.arange(N), selected
        replay = bridge131.score(episode, maps[idx][:, None])
        np.testing.assert_array_equal(y[idx], replay['errors'][:, 0])
    h = sha256()
    bridge131._hash(h, episode.labels, episode.boards[:, :4], episode.bits[:, :4],
                    episode.start, episode.commands, *proxies, codes, k, x, cmd, board,
                    scores, use, ties, reply, maps, result['curve'])
    return dict(errors=y, use=use, ties=ties, codes=codes, digest=h.digest())
