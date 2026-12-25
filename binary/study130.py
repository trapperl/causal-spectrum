"""130. Compare exact placement families with the same compact integer decoder."""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

import forest130 as solver
import motion129 as m
import read130
import reference129
import table130 as model
import world129 as w


BATCH = 64
TRAIN_BATCHES = 128
TEST_BATCHES = 128
ROOTS = dict(fit=18000130, pilot=16000130, stress=16000131,
             familiar=23000000, transfer=23000001)
PILOT = ('pilot', 'stress')
FINAL = ('familiar', 'transfer')
# Each key denotes one independently chosen board. Other arms reuse its reply.
PLANS = ('parity', 'separated', 'forest', 'vote', 'count', 'parity_vertical', 'forest_vertical')
ARMS = (*PLANS, 'forest_direct', 'forest_vote', 'vote_coupled')
PRIMARY = ('parity', 'separated')
METRICS = ('errors', 'last', 'path', 'link_errors', 'first_hit', 'first_union')


def episode(split, index, batch=BATCH):
    """Use the unchanged synthetic generator with new roots and private substreams."""
    a, b, c = (np.random.default_rng([ROOTS[split], index, k]) for k in range(3))
    labels = w._hidden(a, batch, split in ('stress', 'transfer'))
    boards, bits = w._boards(b, batch)
    start, commands = w._forecasts(c, (batch,))
    return w.Episode(labels, boards, bits, start, commands)


def observe(board, reply, bit):
    known = m.observed_np(board, bit)
    return known, read130.read(board, reply, bit)


def calibration(e, training=False):
    n = 5 if training else 4
    board, bit = e.boards[:, :n], e.bits[:, :n]
    reply = m.step_np(board, e.labels[:, None], bit)
    known, positive = observe(board, reply, bit)
    if not np.array_equal(positive, known & e.labels[:, None]):
        raise ValueError('Calibration mismatch')
    if training:
        # Match the 129 mixture. Even rows ignore the fifth observation.
        known[::2, 4] = False
        positive[::2, 4] = False
    return known.any(axis=1), positive.any(axis=1)


def train(batches=TRAIN_BATCHES):
    if not 0 < batches <= TRAIN_BATCHES:
        raise ValueError('Invalid training budget')
    counts = np.zeros((3, len(model.orbits()[1]), 2), np.int64)
    for i in range(batches):
        e = episode('fit', i)
        counts += model.count(*calibration(e, training=True), e.labels)
    return model.fit(counts), counts.sum(axis=(1, 2)).tolist()


@dataclass(frozen=True)
class Questions:
    commands: np.ndarray
    boards: np.ndarray
    scores: np.ndarray


def questions(known, positive, table):
    """Commit every policy using only the four observations and fitted counts."""
    q, _ = model.infer(known, positive, table)
    weights = model.utility(q)
    plans = [solver.design(~known, weights, name) for name in PRIMARY+('forest',)]
    vote = model.utility(model.neighbors(known, positive))
    plans.append(solver.design(~known, vote, 'parity'))
    plans.append(solver.design(~known, np.zeros_like(weights), 'parity'))
    vertical = ~known
    vertical[..., 0] = False
    plans.extend(solver.design(vertical, weights, name) for name in ('parity', 'forest'))
    cmd, board, scores = (np.stack(arrays, axis=1) for arrays in zip(*plans, strict=True))
    for j in (0, 1):
        if (scores[:, j] > scores[:, j+1]).any():
            raise ValueError('Nested optimum decreased')
    placed = m.observed_np(board, cmd)
    if ((placed & known[:, None]).any() or (placed.sum((2, 3, 4)) != w.GRAINS).any()):
        raise ValueError('Unbalanced observation budget')
    if not np.array_equal((placed[:, :3]*weights[:, None]).sum((2, 3, 4)), scores[:, :3]):
        raise ValueError('Placement score mismatch')
    return Questions(cmd, board, scores)


def predict(known, positive, table, plans, replies):
    """Pool only over readings of the same question. Leading axes stay independent."""
    extra, readings = observe(plans.boards, replies, plans.commands)
    k = known[:, None] | extra
    x = positive[:, None] | readings
    q, direct = model.infer(k, x, table)
    vote = model.neighbors(k[:, 2:4], x[:, 2:4])
    channels = (q[:, 0], q[:, 1], q[:, 2], vote[:, 1], q[:, 4],
                q[:, 5], q[:, 6], direct[:, 2], vote[:, 0], q[:, 3])
    maps = np.stack(channels, axis=1) >= model.Q//2
    arm_ids = (0, 1, 2, 3, 4, 5, 6, 2, 2, 3)
    if not np.array_equal(maps & k[:, arm_ids], x[:, arm_ids]):
        raise ValueError('Discarded certified direction')
    return maps, readings


def evaluate(e, table):
    """Only the environment and scorer have the hidden field and future."""
    known, positive = calibration(e)
    plans = questions(known, positive, table)
    replies = m.step_np(plans.boards, e.labels[:, None], plans.commands)
    maps, readings = predict(known, positive, table, plans, replies)
    placed = m.observed_np(plans.boards, plans.commands)
    if not np.array_equal(readings, placed & e.labels[:, None]):
        raise ValueError('False reading')
    raw = reference129.rollouts(e.start[:, None], e.commands[:, None], e.labels, maps)
    metrics = {k: arr[:, :, 0] for k, arr in raw.items()}
    metrics['path'] = metrics['errors'] == 0
    metrics['link_errors'] = (maps ^ e.labels[:, None]).sum(axis=(2, 3, 4))
    values = np.stack([metrics[k] for k in METRICS], axis=-1).astype('<i8')
    # Geometry diagnostics use only what was known when the board was chosen.
    vertical = plans.commands.astype(bool)
    lines = np.where(vertical[..., None, None], plans.boards.swapaxes(-1, -2), plans.boards)
    adjacent = (lines & np.roll(lines, 1, axis=-1)).sum((2, 3))
    mixed = (lines[..., ::2].any(-1) & lines[..., 1::2].any(-1)).sum(-1)
    same = (placed == placed[:, 2:3]).all((2, 3, 4))
    info = np.stack((plans.scores, vertical, adjacent, mixed, same), axis=-1).astype('<i8')
    digest = sha256()
    for a in (known, positive, plans.boards, plans.commands.astype('<i8'), replies, maps,
              e.start, e.commands.astype('<i8'), values, info):
        digest.update(a.tobytes())
    return values, info, digest.digest()


def paired(diff):
    """Make the two-standard-error decision by exact integer cross multiplication."""
    n = len(diff)
    if n < 2 or diff.ndim != 1 or diff.dtype.kind != 'i':
        raise ValueError('Expected paired integer differences')
    s = sum(map(int, diff))
    ss = sum(int(d)**2 for d in diff)
    residual = n*ss-s*s
    clear = (n-1)*s*s > 4*residual
    return dict(n=n, total=s, squares=ss, wins=int((diff > 0).sum()),
                ties=int((diff == 0).sum()), losses=int((diff < 0).sum()),
                gain=s/n, se=(residual/(n*n*(n-1)))**.5,
                supported=s > 0 and clear, adverse=s < 0 and clear)


def summarize(rows):
    values = np.concatenate([row[0] for row in rows])
    info = np.concatenate([row[1] for row in rows])
    record = sha256(b''.join(row[2] for row in rows)).hexdigest()
    n = len(values)
    if values.shape != (n, len(ARMS), len(METRICS)) or info.shape != (n, len(PLANS), 5):
        raise ValueError('Incomplete data')
    if (values < 0).any() or (values[:, :, 0] > 9216).any() or (values[:, :, 1] > 576).any():
        raise ValueError('Invalid counts')
    fields = ('utility', 'vertical', 'adjacent_pairs', 'mixed_lines', 'same_as_forest')
    geometry = {name: dict(zip(fields, info[:, i].sum(0).tolist(), strict=True))
                for i, name in enumerate(PLANS)}
    totals = {name: dict(zip(METRICS, values[:, i].sum(0).tolist(), strict=True))
              for i, name in enumerate(ARMS)}
    contrasts = {}
    for i, name in enumerate(ARMS):
        if name != 'forest':
            contrasts[name] = {k: paired(values[:, i, j]-values[:, 2, j])
                               for j, k in enumerate(METRICS) if k in ('errors', 'last', 'link_errors')}
    contrasts['vertical_only'] = dict(errors=paired(values[:, 5, 0]-values[:, 6, 0]))
    contrasts['separated_vs_parity'] = dict(errors=paired(values[:, 0, 0]-values[:, 1, 0]))
    return dict(worlds=n, digest=record, totals=totals, geometry=geometry, contrasts=contrasts)


def decision(test, pilot=False):
    splits = PILOT if pilot else FINAL
    n = BATCH*(4 if pilot else TEST_BATCHES)
    if set(test) != set(splits) or any(row['worlds'] != n for row in test.values()):
        raise ValueError('Incomplete study')
    checks = {s: {p: test[s]['contrasts'][p]['errors']['supported'] for p in PRIMARY} for s in splits}
    return dict(passed=all(all(d.values()) for d in checks.values()), primary=checks)
