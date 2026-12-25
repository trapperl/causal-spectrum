"""130. Recover directions on mixed-parity probes by propagating arrival bits."""
import numpy as np


N, PER_LINE = 24, 6


def _binary(a):
    a = np.asarray(a)
    if a.dtype != np.bool_:
        if a.dtype.kind not in 'iu' or ((a != 0) & (a != 1)).any():
            raise ValueError('Expected Boolean or binary integer data')
        a = a.astype(bool)
    return a


def _shift(a, n):
    return np.roll(a, n, axis=-1)


def _propagate(x, y=None):
    """Sweep from either end of every landing path, using only empty landings.

    At an occupied source i write p[i] for its positive proposal, zero for
    absent sources. Empty landings obey the following two XOR equations.

        p[i] = 1 XOR y[i-1] XOR p[i-2]
        p[i] = y[i+1] XOR x[i+2] XOR p[i+2]

    A direction becomes known as soon as one equation has no unknown rival.
    The geometry alone determines when this happens. Six passes suffice
    since each line has six sources. Marks block equations at occupied cells.
    """
    left = x & ~_shift(x, 1)
    right = x & ~_shift(x, -1)
    known = ~x
    p = None
    if y is not None:
        p = np.zeros_like(x)
        a = ~_shift(y, 1)
        b = _shift(y, -1) ^ _shift(x, -2)
    for _ in range(PER_LINE):
        use_left = left & _shift(known, 2)
        use_right = right & _shift(known, -2)
        if y is not None:
            p = ((use_left & (a ^ _shift(p, 2))) |
                 (use_right & (b ^ _shift(p, -2))))
        known |= use_left | use_right
    return known.all(axis=-1), p


def legal(lines):
    """Return one Boolean per line indicating a universally readable placement."""
    x = _binary(lines)
    if x.shape[-1:] != (N,):
        raise ValueError('Expected cyclic lines of length 24')
    return (x.sum(axis=-1) == PER_LINE) & _propagate(x)[0]


def read(board, reply, command):
    """Return positive readings [...,24,24,2], zero outside the probed links.

    Horizontal command 0 uses rows. Vertical command 1 uses columns. Each
    line must contain six grains and be readable for all possible replies.
    Replaying the recovered proposals also checks departures and collisions.
    """
    board, reply = _binary(board), _binary(reply)
    if board.shape[-2:] != (N, N) or reply.shape != board.shape:
        raise ValueError('Expected matching 24 by 24 boards')
    v = np.broadcast_to(_binary(command), board.shape[:-2])[..., None, None]
    def orient(a):
        return np.where(v, a.swapaxes(-2, -1), a)
    x, y = orient(board), orient(reply)
    if not (x.sum(axis=-1) == PER_LINE).all():
        raise ValueError('Expected six grains per line')
    complete, p = _propagate(x, y)
    if not complete.all():
        raise ValueError('Placement does not guarantee all readings')
    negative = x & ~p
    arrived = ~x & (_shift(p, 1) ^ _shift(negative, -1))
    left = (p & _shift(arrived, -1)) | (negative & _shift(arrived, 1))
    if not np.array_equal((x & ~left) | arrived, y):
        raise ValueError('Inconsistent probe reply')
    positive = orient(p)
    return np.stack((positive & ~v, positive & v), axis=-1)
