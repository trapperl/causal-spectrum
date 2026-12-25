"""Find directions worth checking when a promised reachable goal looks impossible.

Each proof below lists directions on which the contradiction depends. A single
correction must affect every independent contradiction, so intersect their
lists. Different possible final words are alternatives, so union their lists.
These sets are necessary conditions for repair, not sufficient conditions.
"""
import numpy as np

from spectrum_cuts import Cuts, N
from spectrum_endings import UNKNOWN, _chains, _inverse


def _cut_repairs(links, start, goal):
    cuts = Cuts(links, goal)
    x = np.packbits(start, bitorder='little').view('u8')
    excess = np.bitwise_count(cuts.masks & x).sum(1) > cuts.limits
    if not excess.any():
        return None
    regions = np.unpackbits(cuts.masks[excess].view('u1'), bitorder='little')
    inside = regions.reshape(-1, N, N).astype(bool)
    candidates = np.empty_like(links)
    for b in (0, 1):
        # Only a new outward edge can allow a closed set to lose a grain.
        new_dest = np.where(links[..., b], np.roll(inside, 1, axis=2-b),
                            np.roll(inside, -1, axis=2-b))
        candidates[..., b] = (inside & ~new_dest).all(0)
    return candidates


def _guarded(links, b):
    """Changing either arrow just outside a chain could invalidate its cut."""
    sites = np.arange(N*N).reshape(N, N)
    previous = np.roll(sites, 1, axis=1-b).ravel().tolist()
    following = np.roll(sites, -1, axis=1-b).ravel().tolist()
    for cells, split, select in _chains(links, b):
        local = 0
        for i in (*cells, previous[cells[0]], following[cells[-1]]):
            local |= 1 << (2*i+b)
        yield cells, split, select, local


def _inverse_repairs(links, goal, depth):
    """Attach a bit set of supporting signs to every forced predecessor bit."""
    axes = [tuple(_guarded(links, b)) for b in (0, 1)]

    def visit(state, evidence, left):
        if not left:
            return None  # An ending survived the necessary tests.
        repairs = 0
        for chains in axes:
            prior = [UNKNOWN]*(N*N)
            reasons = [0]*(N*N)
            conflict = None
            for cells, split, select, local in chains:
                forced = _inverse(split, select(state))
                if forced is not None and conflict is not None:
                    continue  # This branch already failed. Look for more failures.
                proof = local
                for i in cells:
                    proof |= evidence[i]  # Unknown cells carry zero evidence.
                if forced is None:
                    conflict = proof if conflict is None else conflict & proof
                    if not conflict:
                        break
                else:
                    for i, value in zip(cells, forced, strict=True):
                        if value != UNKNOWN:
                            prior[i], reasons[i] = value, proof
            if conflict is None:
                conflict = visit(prior, reasons, left-1)
                if conflict is None:
                    return None
            repairs |= conflict
        return repairs

    bits = visit(goal.ravel().tolist(), [0]*(N*N), depth)
    if bits is None:
        return None
    packed = np.frombuffer(bits.to_bytes(2*N*N//8, 'little'), dtype='u1')
    return np.unpackbits(packed, bitorder='little').reshape(links.shape).astype(bool)


def suspects(links, start, goal, steps):
    """Return None if neither test rejects the map, else possible single repairs.

    Use only when a route of exactly this length is known to exist. An empty
    mask means one reversal cannot explain the conflict. The caller must
    remove measured signs before choosing a question.
    """
    links, start, goal = map(np.asarray, (links, start, goal))
    if (links.shape != (N, N, 2) or start.shape != (N, N) or goal.shape != (N, N)
            or any(x.dtype.kind not in 'bui' or ((x != 0) & (x != 1)).any()
                   for x in (links, start, goal))
            or isinstance(steps, bool) or not isinstance(steps, (int, np.integer))
            or not 1 <= steps <= 32):
        raise ValueError('Expected a binary map, two binary boards and 1–32 steps')
    links = links.astype(bool, copy=False)
    if start.sum() != goal.sum():
        return np.zeros_like(links)
    cuts = _cut_repairs(links, start, goal)
    inverse = _inverse_repairs(links, goal, min(6, int(steps)))
    if cuts is None:
        return inverse
    return cuts if inverse is None else cuts & inverse
