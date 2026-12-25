"""133. Buy one readable observation using forecasts made before its reply."""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

import bridge131
import forest130
import influence133
import motion129 as motion
import read130
import spread133
import study130
import table130
import world129 as world


ROOTS = dict(pilot=16300133, stress=16300134, familiar=23300000, transfer=23300001)
PILOT, FINAL = ('pilot', 'stress'), ('familiar', 'transfer')
BATCH, PROXIES, BATCHES, PRACTICE = 32, 32, 256, 4
ARMS = ('uncertainty', 'frequency', 'influence', 'temporal', 'combined', 'shuffled',
        'u_frequency', 'u_influence', 'tiebreak')
PRIMARY = ('uncertainty', 'shuffled')
DIAGNOSTIC = ('flip_low', 'flip_high')
TIE_UNIT = 1+world.GRAINS*(PROXIES*world.HORIZON//4)


@dataclass(frozen=True)
class Practice:
    start: np.ndarray
    commands: np.ndarray
    order: np.ndarray
    axis: np.ndarray


def inputs(split, index, batch=BATCH):
    """Independent streams for hidden fields, public boards, private and proxy paths."""
    if (split not in ROOTS or not 0 <= index < (PRACTICE if split in PILOT else BATCHES)
            or batch < 1):
        raise ValueError('Unexpected stream or batch')
    a, b, c, d, f, g = (np.random.default_rng([ROOTS[split], index, j]) for j in range(6))
    labels = world._hidden(a, batch, split in ('stress', 'transfer'))
    boards, bits = world._boards(b, batch)
    e = world.Episode(labels, boards, bits, *world._forecasts(c, (batch,)))
    shape = (batch, 2, world.N, world.N)
    order = f.permuted(np.broadcast_to(np.arange(world.N), shape), axis=-1)
    return e, Practice(*world._forecasts(d, (batch, PROXIES)), order, g.integers(2, size=batch))


def shuffle(values, known, order):
    """Permute only eligible scores within each movement line, independently per axis."""
    def orient(x):
        return np.stack((x[..., 0], x[..., 1].swapaxes(1, 2)), axis=1)
    lines, blocked = orient(values), orient(known)
    idx = np.argsort(np.where(blocked, world.N, order), axis=-1, stable=True)
    source = np.argsort(blocked, axis=-1, stable=True)
    result = np.empty_like(lines)
    np.put_along_axis(result, idx, np.take_along_axis(lines, source, -1), -1)
    return np.stack((result[:, 0], result[:, 1].swapaxes(1, 2)), axis=-1)


def matched(known, utility, temporal, axis):
    """Low and high temporal scores in one equal-uncertainty group per world.

    Prefer the highest uncertainty with at least four candidates. If no such
    group exists use the largest group, preferring higher uncertainty on ties.
    For a singleton both flips coincide. No world is discarded.
    """
    out = np.empty((len(known), 2), np.int64)
    sizes = np.empty(len(known), np.int64)
    for i, b in enumerate(axis):
        sites = np.flatnonzero(~known[i, ..., b])
        u = utility[i, ..., b].ravel()[sites]
        counts = np.bincount(u, minlength=table130.Q+1)
        key = np.flatnonzero(counts >= min(4, int(counts.max())))[-1]
        ids = sites[u == key]
        scores = temporal[i, ..., b].ravel()[ids]
        sizes[i] = len(ids)
        out[i] = 2*ids[[scores.argmin(), len(ids)-1-scores[::-1].argmax()]]+b
    return out, sizes


@dataclass(frozen=True)
class Plans:
    commands: np.ndarray
    boards: np.ndarray
    metrics: dict
    pair: np.ndarray
    pair_info: dict


def choose(known, positive, table, practice):
    """Only the four observations and independent draws are available here."""
    prior = table130.infer(known, positive, table)[0]
    u = table130.utility(prior)
    f, p, t = influence133.signals(prior >= table130.Q//2, practice.start, practice.commands)
    if ((p > f).any() or (t > PROXIES*world.HORIZON).any()
            or not np.array_equal(t > 0, p > 0)):
        raise ValueError('Invalid visit counts')
    weights = (u, f, p, t, u*t, u*shuffle(t, known, practice.order), u*f, u*p,
               TIE_UNIT*u+t//4)
    designs = [forest130.design(~known, w) for w in weights]
    bits, boards, scores = (np.stack(col, axis=1) for col in zip(*designs, strict=True))
    placed = motion.observed_np(boards, bits)
    lines = np.where(bits[..., None, None], boards.swapaxes(-1, -2), boards)
    count = placed.sum((2, 3, 4))
    if (not read130.legal(lines).all() or (placed & known[:, None]).any()
            or (count != world.GRAINS).any()):
        raise ValueError('Question is unreadable, repeats a link or exceeds the budget')
    def measured(x):
        return (placed*x[:, None]).sum((2, 3, 4))
    U, T, C = measured(u), measured(t), measured(u*t)
    if (not np.array_equal(scores, (placed*np.stack(weights, 1)).sum((2, 3, 4)))
            or (U > U[:, :1]).any() or (U[:, -1] != U[:, 0]).any()
            or (C > C[:, 4:5]).any() or (T > T[:, 3:4]).any()):
        raise ValueError('Placement objective mismatch')
    metrics = dict(new_links=count, vertical=bits, uncertainty=U, temporal=T, combined=C,
                   overlap=(placed & placed[:, :1]).sum((2, 3, 4)))
    pair, sizes = matched(known, u, t, practice.axis)
    def select(x):
        return np.take_along_axis(x.reshape(len(known), -1), pair, axis=1)
    if ((select(u)[:, 0] != select(u)[:, 1]).any() or select(known).any()
            or (select(t)[:, 0] > select(t)[:, 1]).any()):
        raise ValueError('Invalid matched pair')
    info = dict(utility=select(u), temporal=select(t), sizes=sizes, vertical=practice.axis)
    return Plans(bits, boards, metrics, pair, info)


def complete(known, positive, table, plans, replies):
    added, obs = study130.observe(plans.boards, replies, plans.commands)
    k = known[:, None] | added
    x = positive[:, None] | obs
    maps = table130.infer(k, x, table)[0] >= table130.Q//2
    if not np.array_equal(maps & k, x):
        raise ValueError('Lost a measured bit')
    return maps, added, obs


def evaluate(e, practice, table, scorer=spread133.measure):
    known, positive = study130.calibration(e)
    plans = choose(known, positive, table, practice)
    replies = motion.step_np(plans.boards, e.labels[:, None], plans.commands)
    maps, added, obs = complete(known, positive, table, plans, replies)
    if not np.array_equal(obs, added & e.labels[:, None]):
        raise ValueError('False reading')

    # Scorer-only interventions. Flip one link in each of two copies of truth.
    # The identity of these links was fixed before receiving any answer.
    b = len(known)
    flips = np.repeat(e.labels.reshape(b, 1, -1), 2, axis=1)
    flips[np.arange(b)[:, None], np.arange(2), plans.pair] ^= True
    all_maps = np.concatenate((maps, flips.reshape(b, 2, 24, 24, 2)), axis=1)
    scores = scorer(e, all_maps)
    actual = influence133.signals(e.labels, e.start[:, None], e.commands[:, None])[2]
    remaining = np.take_along_axis(actual.reshape(b, -1), plans.pair, axis=1)
    first = np.where(remaining == 0, 0, world.HORIZON+1-remaining)
    if ((scores['link_errors'][:, -2:] != 1).any()
            or not np.array_equal(first, scores['first_bad'][:, -2:])):
        raise ValueError('Single flip divergence theorem failed')
    relation = e.labels[..., 0] ^ e.labels[..., 1]
    constant = relation.all((1, 2)) | ~relation.any((1, 2))
    h = sha256()
    bridge131._hash(h, e.labels, known, positive, practice.start, practice.commands,
                    practice.order, practice.axis, plans.commands, plans.boards, replies,
                    plans.pair, all_maps, e.start, e.commands, *(scores[k] for k in sorted(scores)))
    return scores, plans.metrics, plans.pair_info, constant, h.digest()
