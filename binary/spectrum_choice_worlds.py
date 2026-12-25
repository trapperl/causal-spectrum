"""Independent environment for asking versus searching on 32-move goals.

Only the target memory, start and goal go to the planner. The evaluator
keeps the layout, challenge seed, scenario and generating commands private.
Changing the sender never changes the actual target or the goal.
"""
import numpy as np

import spectrum
import spectrum_demo as demo
import world126


KINDS = ('valid', 'exception', 'rivals', 'missing', 'broken')


def reply(actual, cmd, board):
    """Reset to a probe and return one reply from the independent simulator."""
    if not isinstance(cmd, (int, np.integer, np.bool_)) or cmd not in (0, 1):
        raise ValueError('Expected a binary command')
    board = np.asarray(board)
    if (board.shape != (24, 24) or board.dtype.kind not in 'bui'
            or ((board != 0) & (board != 1)).any()):
        raise ValueError('Expected a binary 24×24 probe')
    return world126.step(board[None].astype('u1'), actual[None], int(cmd))[0].astype(bool)


def _packet(seed, role, faults):
    layout = demo._layout(seed, role)
    if faults:
        # Draw without replacement from the 432 unmeasured vertical signs.
        # The first exception is shared across conditions for a given seed.
        available = np.flatnonzero(np.indices((24, 24))[0] % 4 != 0)
        chosen = np.random.default_rng([seed, 31]).permutation(available)[:faults]
        layout[chosen//24, chosen % 24, 1] ^= True
    source = spectrum.World()
    demo._learn(source, layout)
    return source.export_rule()


def setup(seed, kind):
    """Return target memory, hidden layout, start, goal and target board count.

    Each sender pays for eight direct resets separately. Sender histories and
    layout labels are never copied into the target's memory.
    """
    if kind not in KINDS:
        raise ValueError('Unknown evidence condition')
    actual = demo._layout(seed, 3)
    memory = spectrum.Memory()
    world = memory.world('target')
    if kind == 'rivals':
        packets = [_packet(seed, 1, 0), _packet(seed, 4, 1)]
        if np.random.default_rng([seed, 32]).integers(2):
            packets.reverse()
        for packet in packets:
            world.offer(packet)
    elif kind != 'missing':
        world.offer(_packet(seed, 1, {'valid': 0, 'exception': 1, 'broken': 6}[kind]))

    boards = 0
    for cmd, phases in enumerate((4, 3 if kind == 'missing' else 1)):
        stripe = np.indices((24, 24))[1-cmd] % 4
        for phase in range(phases):
            board = stripe == phase
            world.observe(cmd, board, reply(actual, cmd, board))
            boards += 1
    start, witness = demo._challenge(seed, 20)
    goal = demo._replay(actual, start, witness)[-1]
    return memory, actual, start, goal, boards
