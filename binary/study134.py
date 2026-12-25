"""134. Three paired questions, a private forecast, and a single-exception stress test."""
from hashlib import sha256

import numpy as np

import adapt134 as adapt
import bridge131
import motion129 as motion
import read130
import spread133
import study130
import table130
import world129 as world


BATCH = 32
PILOT = ('pilot', 'stress', 'spot')
FINAL = ('familiar', 'transfer', 'exception')
ROOTS = dict(zip(PILOT+FINAL, (16400134, 16400135, 16400136, 23400000, 23400001, 23400002)))
BATCHES = dict(zip(PILOT+FINAL, (4, 4, 4, 256, 256, 64)))


def inputs(split, index, batch=BATCH):
    if split not in ROOTS or not 0 <= index < BATCHES[split] or batch < 1:
        raise ValueError('Invalid study stream or batch')
    a, b, c, d, f = (np.random.default_rng([ROOTS[split], index, i]) for i in range(5))
    exception = None
    if split in ('spot', 'exception'):
        base = world._smooth(a, batch)
        other = base ^ a.integers(2, size=(batch, 1, 1)).astype(bool)
        exception = f.integers(world.N**2, size=batch)
        other.reshape(batch, -1)[np.arange(batch), exception] ^= True
        labels = np.stack((base, other), axis=-1)
    else:
        labels = world._hidden(a, batch, split in ('stress', 'transfer'))
    e = world.Episode(labels, *world._boards(b, batch), *world._forecasts(c, (batch,)))
    return e, world._forecasts(d, (batch, adapt.PROXIES)), exception


def choose(known, positive, table, proxies, reference=False):
    """All plans precede any reply. Reference uses 130 lookup and the two controls."""
    zeros, ones = adapt.witnesses(known, positive)
    use_u = adapt.gate(known, positive)
    # Only observations reach 0 or Q in the unmodified third lookup table.
    d = table130.lookup(known, positive, table)[..., 2]
    z, o = (np.count_nonzero(d == v, axis=(1, 2)) for v in (0, table130.Q))
    direct = ((z >= 16) & (o == 0)) | ((o >= 16) & (z == 0))
    if not (np.array_equal(zeros, z) and np.array_equal(ones, o) and np.array_equal(use_u, direct)):
        raise ValueError('Adaptive switch disagrees with the 130 table')
    plans = [adapt.plan(known, positive, table, name, proxies) for name in adapt.POLICIES[:2]]
    if reference:
        plans.append((np.where(direct, plans[0][0], plans[1][0]),
                      np.where(direct[:, None, None], plans[0][1], plans[1][1])))
    else:
        plans.append(adapt.plan(known, positive, table, 'adaptive', proxies))
    commands, boards = (np.stack(col, axis=1) for col in zip(*plans, strict=True))
    added = motion.observed_np(boards, commands)
    lines = np.where(commands[..., None, None], boards.swapaxes(-1, -2), boards)
    if (not read130.legal(lines).all() or (added & known[:, None]).any()
            or (lines.sum(-1) != 6).any() or (added.sum((2, 3, 4)) != world.GRAINS).any()):
        raise ValueError('Unbalanced or unreadable observation')
    return commands, boards, zeros, ones, use_u


def evaluate(e, proxies, exception, table, reference=False):
    known, positive = study130.calibration(e)
    cmd, boards, zeros, ones, use_u = choose(known, positive, table, proxies, reference)
    replies = motion.step_np(boards, e.labels[:, None], cmd)
    added, obs = study130.observe(boards, replies, cmd)
    k, x = known[:, None] | added, positive[:, None] | obs
    maps = table130.infer(k, x, table)[0] >= table130.Q//2
    if not np.array_equal(obs, added & e.labels[:, None]) or not np.array_equal(maps & k, x):
        raise ValueError('Incorrect read or completion')
    scorer = spread133.measure_reference if reference else spread133.measure
    scores = scorer(e, maps)
    i = np.arange(len(known))
    picked = (~use_u).astype(int)
    for arr in (cmd, boards, replies, maps, *scores.values()):
        if not np.array_equal(arr[:, 2], arr[i, picked]):
            raise ValueError('Adaptive prediction differs from selected control')

    # Scorer-only information. No true grouping or exception address enters choose.
    relation = e.labels[..., 0] ^ e.labels[..., 1]
    constant = (relation == relation[:, :1, :1]).all((1, 2))
    info = dict(zeros=zeros, ones=ones, use_u=use_u, constant=constant,
                overlap=(added[:, 0] & added[:, 1]).sum((1, 2, 3)))
    if exception is not None:
        count = relation.sum((1, 2))
        minority = relation ^ (count > world.N**2//2)[:, None, None]
        if not (minority.sum((1, 2)) == 1).all() or not minority.reshape(len(i), -1)[i, exception].all():
            raise ValueError('Expected exactly one exception')
        spot = known.all(-1).reshape(len(i), -1)[i, exception]
        if not np.array_equal(use_u, ((zeros+ones) >= 16) & ~spot):
            raise ValueError('Inconsistent exception evidence')
        info['spot'] = spot
    after = k.all(-1)
    differ = x[..., 0] ^ x[..., 1]
    scores['contradiction'] = ((after & differ).any((2, 3)) &
                               (after & ~differ).any((2, 3))).astype(np.int64)
    if exception is not None:
        final_spot = after.reshape(len(i), 3, -1)[i, :, exception]
        if not np.array_equal(scores['contradiction'], final_spot & (after.sum((2, 3)) > 1)):
            raise ValueError('Incorrect post-question evidence')
    h = sha256()
    bridge131._hash(h, e.labels, e.boards[:, :4], e.bits[:, :4], known, positive,
                    *proxies, cmd, boards, replies, maps, e.start, e.commands,
                    *(info[k] for k in sorted(info)), *(scores[k] for k in sorted(scores)))
    return scores, info, h.digest()
