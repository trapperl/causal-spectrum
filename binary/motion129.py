"""129. Boolean torus simulation, certified readings and graph 110 forecasts.

Boards have shape (..., 24, 24), directions (..., 24, 24, 2). One command
per board selects horizontal (0) or vertical (1) motion. Leading axes can
include any number of candidate panels. All returned arrays are Boolean.
"""
from functools import lru_cache
from itertools import product

import numpy as np

from network126 import torch
import world126


N, PER_LINE = 24, 6


def _orient(x, vertical):
    # Transpose once per vertical board so the inner axis is always motion.
    return torch.where(vertical, x.transpose(-2, -1), x)


def _inputs(board, links, command):
    v = command.bool()[..., None, None]
    x = _orient(board.bool(), v)
    plus = torch.where(v, links[..., 1].transpose(-2, -1), links[..., 0]).bool()
    return v, x, plus


def step(board, links, command):
    """Simulator. Two proposals collide, one enters an initially empty cell."""
    v, x, plus = _inputs(board, links, command)
    a, b = x & plus, x & ~plus
    entered = ~x & (torch.roll(a, 1, -1) ^ torch.roll(b, -1, -1))
    left = (a & torch.roll(entered, -1, -1)) | (b & torch.roll(entered, 1, -1))
    return _orient((x & ~left) | entered, v)


@lru_cache(maxsize=1)
def _check_graph():
    """Verify the Boolean specialization for both commands before using it."""
    for table in world126.tables():
        for x, count, target, incoming in product(range(2), range(3), range(2), range(3)):
            index = ((x*3 + count)*3 + target)*3 + incoming
            value = (target or incoming == 2) if x else count == 1
            if table[index] != value:
                raise ValueError('Unexpected graph 110 truth table')


def forecast(board, links, command):
    """Evaluate the frozen graph using single and double proposal indicators."""
    _check_graph()
    v, x, plus = _inputs(board, links, command)
    a = torch.roll(x & plus, 1, -1)
    b = torch.roll(x & ~plus, -1, -1)
    blocked = x | (a & b)
    stays = torch.where(plus, torch.roll(blocked, -1, -1), torch.roll(blocked, 1, -1))
    return _orient(torch.where(x, stays, a ^ b), v)


def observed(board, command):
    """Mask of measured links on a legal 129 placement."""
    v = command.bool()[..., None, None]
    x = board.bool()
    return torch.stack((x & ~v, x & v), dim=-1)


def read(board, reply, command):
    """Decode all placed directions from the two boards and command alone.

    In each line six origins have the same parity. Their adjacent cells
    start empty. At origin i, arrival at i-1 is the XOR of a negative
    proposal from i and a positive one from i-2. Write p for the positive
    proposals, zero off the placement. Then p[i] = NOT reply[i-1] XOR
    p[i-2] on the placement. The longest possible chain has six origins,
    including across the seam, so six parallel passes recover every bit.
    """
    v = command.bool()[..., None, None]
    x = _orient(board.bool(), v)
    base = x & ~torch.roll(_orient(reply.bool(), v), 1, -1)
    p = base
    for _ in range(PER_LINE-1):
        p = base ^ (x & torch.roll(p, 2, -1))
    return observed(_orient(p, v), command)


def _cpu(fn, board, links, command):
    """Run the original independent uint8 implementation on mixed commands."""
    x, d, b = np.broadcast_arrays(np.asarray(board, 'u1')[..., None],
                                  np.asarray(links, 'u1'), np.asarray(command)[..., None, None, None])
    shape = x.shape[:-1]
    boards = x[..., 0].reshape(-1, N, N)
    directions = d.reshape(-1, N, N, 2)
    commands = b[..., 0, 0, 0].reshape(-1)
    out = np.empty_like(boards, dtype=bool)
    for bit in (0, 1):
        mask = commands == bit
        out[mask] = fn(boards[mask], directions[mask], bit)
    return out.reshape(shape)


def step_np(board, links, command):
    return _cpu(world126.step, board, links, command)


def forecast_np(board, links, command):
    _check_graph()
    return _cpu(world126.predict, board, links, command)


def observed_np(board, command):
    x = np.asarray(board, bool)
    v = np.asarray(command, bool)[..., None, None]
    return np.stack((x & ~v, x & v), axis=-1)


def read_np(board, reply, command):
    """Independent sweep in the other direction, recovering negative proposals."""
    v = np.asarray(command, bool)[..., None, None]
    def orient(x):
        x = np.asarray(x, bool)
        return np.where(v, x.swapaxes(-1, -2), x)
    x, y = orient(board), orient(reply)
    negative = np.zeros_like(x)
    for _ in range(PER_LINE):
        negative = x & (~np.roll(y, -1, axis=-1) ^ np.roll(negative, -2, axis=-1))
    return observed_np(orient(x & ~negative), command)


def _practice():
    rng = np.random.default_rng(129301)
    commands = np.indices((4, 8)).sum(axis=0) % 2 != 0
    shape = (*commands.shape, N, N)
    links = rng.random((*shape, 2)) < .5
    boards = rng.random(shape) < .4
    # Some legal panels have a full six-grain chain crossing the seam.
    offsets = rng.integers(2, size=(*shape[:-1], 1))
    coords = 2*rng.random((*shape[:-1], N//2)).argsort(axis=-1)[..., :PER_LINE]+offsets
    coords[0] = (np.arange(PER_LINE)*2+20) % N
    rows = np.zeros(shape, bool)
    np.put_along_axis(rows, coords, True, axis=-1)
    panels = np.where(commands[..., None, None], rows.swapaxes(-2, -1), rows)
    return boards, panels, links, commands


def parity(device='cuda'):
    """Compare against NumPy exactly on CPU and the requested Torch device."""
    boards, panels, links, commands = _practice()
    truth = step_np(boards, links, commands)
    reply = step_np(panels, links, commands)
    mask = observed_np(panels, commands)
    np.testing.assert_array_equal(truth, forecast_np(boards, links, commands))
    np.testing.assert_array_equal(read_np(panels, reply, commands), mask & links)
    for where in dict.fromkeys(('cpu', device)):
        x, p, d, b = (torch.as_tensor(a, device=where) for a in (boards, panels, links, commands))
        y = step(p, d, b)
        for result, ref in ((step(x, d, b), truth), (forecast(x, d, b), truth), (y, reply),
                            (forecast(p, d, b), reply), (observed(p, b), mask),
                            (read(p, y, b), mask & links)):
            if result.dtype != torch.bool:
                raise ValueError('Expected Boolean predictions')
            np.testing.assert_array_equal(result.cpu().numpy(), ref)
    return dict(seed=129301, boards=commands.size, panels=commands.size,
                measured_links=int(mask.sum()), mismatches=0)
