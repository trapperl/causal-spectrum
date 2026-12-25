"""138. Local value of reading one sign under the four-board fallback.

Freeze the current local masses. This ignores changes to neighboring inputs
and global gates after a reply. The units are expected sign mistakes avoided,
not forecast cells. Each site is rounded once per score, then summed.
"""
from fractions import Fraction

import numpy as np

import except135
import geometry135
import read130
import reference135
import table130 as model

Q = model.Q


def _evidence(k, x, table, reference=False):
    """Reconstruct 135's fallback before rounding the two marginal estimates."""
    paired, minority, info = except135.evidence(k, x)
    geometry = reference135.geometry if reference else geometry135.statistics
    cluster = geometry(paired, minority)['clustered']
    n, m = info['pairs'], info['minority']
    unanimous = (n >= 16) & (m == 0)
    count = info['eligible'] & ~cluster
    rate = model.rounded(Q*m, np.maximum(n, 1)).clip(1, Q-1)
    prior = np.where(info['majority'], Q-rate, rate)
    evidence = model.lookup(k, x, table)
    replace = (unanimous | count)[:, None, None] & ~paired
    evidence[..., 2] = np.where(replace, prior[:, None, None], evidence[..., 2])
    return evidence


def _site(a, b, d):
    """Row = probed sign, column = partner. Inputs use signed 64-bit units."""
    a, b, d = (np.asarray(v, dtype=np.int64) for v in (a, b, d))
    m00, m01 = (Q-a)*(Q-b)*(Q-d), (Q-a)*b*d
    m10, m11 = a*(Q-b)*d, a*b*(Q-d)
    z = m00+m01+m10+m11
    if (z <= 0).any():
        raise ValueError('Inconsistent joint evidence')
    direct = np.minimum(m00+m01, m10+m11)
    peer = np.minimum(m00+m10, m01+m11)
    remaining = np.minimum(m00, m01)+np.minimum(m10, m11)
    # The four masses are a subset of the eight products summing to Q**3.
    # Each gain is at most z, so scaled numerators fit in Q**4 = 2**48.
    return model.rounded(Q*np.stack([direct, direct+peer-remaining]), z)


def _reference(evidence, cmd, board):
    """Sum exact rational gains from maximizing correct decisions per outcome."""
    totals = np.zeros((2, len(cmd)), np.int64)
    for i, c in enumerate(cmd):
        for h, v, d in evidence[i][board[i]].tolist():
            a, b = (v, h) if c else (h, v)
            row0 = ((Q-a)*(Q-b)*(Q-d), (Q-a)*b*d)
            row1 = (a*(Q-b)*d, a*b*(Q-d))
            z = sum(row0)+sum(row1)
            gain = z-max(sum(row0), sum(row1))
            before = max(map(sum, zip(row0, row1)))
            extra = max(row0)+max(row1)-before
            totals[0, i] += round(Fraction(Q*gain, z))
            totals[1, i] += round(Fraction(Q*(gain+extra), z))
    return totals


def scores(k, x, table, cmd, board, reference=False):
    """Return [direct, joint] × batch, in units of 1/4096 mistakes avoided."""
    cmd, board = np.asarray(cmd), np.asarray(board)
    if (k.ndim != 4 or not len(k) or board.shape != k.shape[:-1] or board.dtype != bool
            or cmd.shape != (len(k),) or cmd.dtype.kind not in 'biu'
            or ((cmd != 0) & (cmd != 1)).any()):
        raise ValueError('Expected one Boolean board and binary command per world')
    vertical = cmd[:, None, None].astype(bool)
    lines = np.where(vertical, board.swapaxes(1, 2), board)
    if not read130.legal(lines).all() or (board & np.where(vertical, k[..., 1], k[..., 0])).any():
        raise ValueError('Expected 144 new readable signs')
    evidence = _evidence(k, x, table, reference)
    if reference:
        return _reference(evidence, cmd, board)
    h, v, d = evidence[board].reshape(len(k), 144, 3).transpose(2, 0, 1)
    a, b = np.where(cmd[:, None], v, h), np.where(cmd[:, None], h, v)
    return _site(a, b, d).sum(-1, dtype=np.int64)
