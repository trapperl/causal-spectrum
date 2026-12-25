"""131. Pair the frozen 129 networks with 130's placement and readout proof."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

import assess131 as audit
import forest130
import menu129
import motion129 as motion
import read130
import run130
import study130
import table130
import world129 as world


ROOTS = dict(smoke=16100131, stress=16100132, familiar=23100000, transfer=23100001)
PRACTICE = ('smoke', 'stress')
# Use the unchanged 129 menu generator on disjoint indices of its noise stream.
MENU_BASE = dict(smoke=1310000, stress=1311000, familiar=1312000, transfer=1313000)
TABLE = Path('results/130-forest/model.u16')
TABLE_SHA = 'f8f2d6b9cde007135ecf92f1a681ec8618ab6bc94b85277f4ea2b0ae7bd13daa'
# Seven questions. Two additional controls cross the table and neural decoders.
QUESTION = dict(hybrid=0, variance=1, learned=2, parity=3, table=4,
                table_board_neural=4, neural_board_table=0, vertical_parity=5,
                vertical_forest=6)
ORDER = tuple(QUESTION[k] for k in audit.ARMS)


def load_table():
    table = run130.load(TABLE)
    if sha256(table.tobytes()).hexdigest() != TABLE_SHA:
        raise ValueError('Unexpected 130 weights')
    return table


def episode(split, index, batch=audit.BATCH):
    if split not in ROOTS or not 0 <= index < audit.BATCHES or batch < 1:
        raise ValueError('Invalid stream, index or size')
    a, b, c = (np.random.default_rng([ROOTS[split], index, j]) for j in range(3))
    labels = world._hidden(a, batch, split in ('stress', 'transfer'))
    boards, bits = world._boards(b, batch)
    start, commands = world._forecasts(c, (batch,))
    return world.Episode(labels, boards, bits, start, commands)


def _hash(digest, *arrays):
    for a in arrays:
        digest.update(a.astype('u1' if a.dtype == np.bool_ else '<i8', copy=False).tobytes())


def signature():
    """Generator, practice menu, and immutable table. No scored examples."""
    digest = sha256()
    digest.update(load_table().tobytes())
    for split in PRACTICE:
        e = episode(split, 0)
        noise, slots = menu129._draws('smoke', MENU_BASE[split], len(e.start))
        _hash(digest, e.labels, e.boards, e.bits, e.start, e.commands, noise, slots)
    return digest.hexdigest()


@dataclass(frozen=True)
class Plans:
    commands: np.ndarray
    boards: np.ndarray


def choose(known, positive, table, predict, menu_index):
    """No hidden field, answers, future or generator labels enter a predictor."""
    p = predict.decode(known, positive)
    if (p.dtype != np.float32 or p.shape != known.shape or not ((p >= 0) & (p <= 1)).all()
            or not np.array_equal(p[known], positive[known])):
        raise ValueError('Invalid decoder prior')
    candidates, bits, choices = menu129.make_np(known, p, 'smoke', menu_index)
    winner = predict.rank(known, positive, p, candidates, bits)
    if (winner.shape != (len(known),) or winner.dtype.kind not in 'iu'
            or not ((winner >= 0) & (winner < menu129.COUNT)).all()):
        raise ValueError('Invalid 129 winner')

    def selected(slots):
        where = np.arange(len(known)), slots
        return bits[where], candidates[where]

    utility = table130.utility(np.rint(p * table130.Q).astype(np.int64))
    small = table130.utility(table130.infer(known, positive, table)[0])
    eligible = ~known
    vertical = eligible.copy()
    vertical[..., 0] = False
    design = forest130.design
    forest = design(eligible, utility)
    parity = design(eligible, utility, 'parity')
    fixed = design(vertical, utility)
    fixed_parity = design(vertical, utility, 'parity')
    plans = [forest[:2], selected(choices['variance']), selected(winner), parity[:2],
             design(eligible, small)[:2], fixed_parity[:2], fixed[:2]]
    commands, boards = (np.stack(col, axis=1) for col in zip(*plans, strict=True))
    placed = motion.observed_np(boards, commands)
    lines = np.where(commands[..., None, None], boards.swapaxes(-1, -2), boards)
    if ((placed & known[:, None]).any() or not read130.legal(lines).all()
            or not (placed.sum((2, 3, 4)) == world.GRAINS).all()
            or not (commands[:, 5:] == 1).all()):
        raise ValueError('Unreadable, repeated or incomplete question')
    # The menu can break ties differently, but includes a parity optimum.
    scores = (placed*utility[:, None]).sum((2, 3, 4))
    if (not np.array_equal(scores[:, 1], scores[:, 3])
            or (scores[:, 2] > scores[:, 1]).any() or (scores[:, 3] > scores[:, 0]).any()
            or (scores[:, 5] > scores[:, 6]).any() or (scores[:, 6] > scores[:, 0]).any()):
        raise ValueError('Violation of nested placement bounds')
    return Plans(commands, boards)


def complete(known, positive, table, predict, plans, replies):
    """Use only the corresponding reply. Clamp observations before forecasting."""
    added, readings = study130.observe(plans.boards, replies, plans.commands)
    k, x = known[:, None] | added, positive[:, None] | readings
    # Keep each world at the same position in equal-sized neural batches.
    neural = [predict.complete(k[:, j], x[:, j]) for j in range(7)]
    if any(y.shape != known.shape or y.dtype != np.bool_ for y in neural):
        raise ValueError('Invalid completion')
    small = table130.infer(k[:, (4, 0)], x[:, (4, 0)], table)[0] >= table130.Q//2
    maps = {arm: neural[j] for arm, j in QUESTION.items()}
    maps.update(table=small[:, 0], neural_board_table=small[:, 1])
    result = np.stack([maps[arm] for arm in audit.ARMS], axis=1)
    if not np.array_equal(result & k[:, ORDER], x[:, ORDER]):
        raise ValueError('Lost a certified direction')
    return result, added, readings


def score(e, maps):
    """Use the 110 graph on predictions and an independent simulator for truth."""
    actual, forecast = e.start, e.start[:, None]
    total = 0
    for i, bit in enumerate(e.commands.T):
        actual = motion.step_np(actual, e.labels, bit)
        forecast = motion.forecast_np(forecast, maps, bit[:, None])
        wrong = (forecast ^ actual[:, None]).sum((2, 3))
        if i == 0:
            first = wrong
        total = total + wrong
    d = e.labels[..., 0] ^ e.labels[..., 1]
    return dict(errors=total, last=wrong, first=first,
                link_errors=(maps ^ e.labels[:, None]).sum((2, 3, 4)),
                global_pair=d.all((1, 2)) | ~d.any((1, 2)))


def evaluate(e, table, predict, menu_index, digest=None):
    known, positive = study130.calibration(e)
    plans = choose(known, positive, table, predict, menu_index)
    replies = motion.step_np(plans.boards, e.labels[:, None], plans.commands)
    maps, added, readings = complete(known, positive, table, predict, plans, replies)
    if not np.array_equal(readings, added & e.labels[:, None]):
        raise ValueError('False reading')
    row = score(e, maps)
    row.update(new_links=added[:, ORDER].sum((2, 3, 4)), command=plans.commands[:, ORDER],
               same_board=(added[:, ORDER] == added[:, :1]).all((2, 3, 4)),
               same_129=(added[:, 1] == added[:, 2]).all((1, 2, 3)))
    if digest is not None:
        _hash(digest, e.labels, known, positive, plans.commands, plans.boards, replies,
              maps, e.start, e.commands, row['errors'], row['first'], row['last'])
    return row
