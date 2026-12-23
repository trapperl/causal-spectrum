"""Experiment 006. Split competing formula behaviors using observable answers.

The bank contains one row per distinct behavior. Compare the old and new
tiers separately, but use every globally best behavior to choose a probe.
No reference output other than the demonstrations and paid answers enters.
"""
from operator import index

import numpy as np


PROBES = 8
DEMOS = 16
CHUNK = 512


def _array(value, shape, limit, dtype=np.int64):
    a = np.asarray(value)
    if (a.shape != shape or a.dtype.kind not in 'iub'
            or (a.size and (a.min() < 0 or a.max() >= limit))):
        raise ValueError(f'Expected integer array {shape} with values below {limit}')
    return np.array(a, dtype=dtype, copy=True, order='C')


def _inputs(table, old_count, demos, values, available, order):
    t, d = np.asarray(table), np.asarray(demos)
    old_count = index(old_count)
    # This bound keeps both dense device workspaces and vote totals bounded.
    if not t.ndim or not d.ndim or not 0 < old_count < len(t) <= 80000:
        raise ValueError('Expected two nonempty tiers totalling at most 80000 rows')
    n = len(d)
    table = _array(t, (len(t), 64), 4, np.uint8)
    demos = _array(d, (n, DEMOS), 64)
    values = _array(values, (n, DEMOS), 4)
    allowed = _array(available, (n, 64), 2, bool)
    priority = _array(order, (n, 64), 64)
    if (np.diff(np.sort(demos, axis=1), axis=1) == 0).any():
        raise ValueError('Demonstrations must be distinct')
    if (np.sort(priority, axis=1) != np.arange(64)).any():
        raise ValueError('Expected a permutation of row priorities')
    allowed[np.arange(n)[:, None], demos] = False
    if (allowed.sum(axis=1) < PROBES).any():
        raise ValueError('Insufficient permitted rows after excluding demonstrations')
    return table, old_count, demos, values, allowed, priority


def _tier(misses, offset):
    """Get the gap by removing just the first winner, retaining other ties."""
    ix = np.arange(len(misses))
    ids = misses.argmin(axis=1)
    best = misses[ix, ids].astype(np.int64)
    ties = (misses == best[:, None]).sum(axis=1)
    if misses.shape[1] == 1:
        gap = np.full(len(ids), 25, dtype=np.int64)
    else:
        misses[ix, ids] = 25
        gap = misses.min(axis=1) - best
        misses[ix, ids] = best
    return np.column_stack((ids + offset, best, ties, gap))


def _cpu(inputs, ask, directed, guard):
    table, old, demos, values, allowed, priority = inputs
    n = len(demos)
    allowed = allowed.copy()
    rows = np.ascontiguousarray(table.T)
    stats = np.empty((n, PROBES+1, 2, 4), dtype=np.int64)
    picks = np.empty((n, PROBES), dtype=np.int64)
    split = np.empty((n, PROBES+1), dtype=np.int64)
    misses = np.zeros((n, len(table)), dtype=np.uint8)
    for j in range(DEMOS):
        misses += rows[demos[:, j]] != values[:, j, None]
    columns = np.arange(64, dtype=np.int64)*4
    for step in range(PROBES+1):
        guard()
        stats[:, step, 0] = _tier(misses[:, :old], 0)
        stats[:, step, 1] = _tier(misses[:, old:], old)
        best = stats[:, step, :, 1].min(axis=1)
        for i in range(n):
            ids = np.flatnonzero(misses[i] == best[i])
            # Twice the number of disagreeing pairs. Equal scores fall
            # back to the same priority used by the random control.
            hist = np.bincount((columns+table[ids]).ravel(), minlength=256).reshape(64, 4)
            score = len(ids)**2 - (hist*hist).sum(axis=1)
            split[i, step] = ((score > 0) & allowed[i]).any()
            if step < PROBES:
                rank = score*64 + priority[i] if directed else priority[i]
                picks[i, step] = np.where(allowed[i], rank, -1).argmax()
        if step < PROBES:
            key = picks[:, step]
            answer = _array(ask(step, key.copy()), (n,), 4)
            allowed[np.arange(n), key] = False
            misses += rows[key] != answer[:, None]
    return stats, picks, split


def _cuda_tier(hits, offset, count, dest):
    """First maximum and margin to the next hit count on the device."""
    best, ids = hits.max(dim=1)
    dest[:, 0] = ids + offset
    dest[:, 1] = count - best
    dest[:, 2] = (hits == best[:, None]).sum(dim=1)
    if hits.shape[1] == 1:
        dest[:, 3] = 25
    else:
        hits.scatter_(1, ids[:, None], -1.0)
        dest[:, 3] = best - hits.amax(dim=1)
        hits.scatter_(1, ids[:, None], best[:, None])
    return best


def _cuda(inputs, ask, directed, torch, guard):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    table, old, demos, values, allowed, priority = inputs
    n = len(demos)
    one_hot = np.zeros((len(table), 256), dtype=np.float32)
    one_hot[np.arange(len(table))[:, None], 4*np.arange(64)+table] = 1
    seen = np.zeros((n, 256), dtype=np.float32)
    seen[np.arange(n)[:, None], 4*demos+values] = 1
    # Input factors are binary, with nonnegative partial sums of at most
    # 24 for matches and 80000 for votes. Float32 represents them exactly.
    x, context, mask, tie = (torch.from_numpy(a).to('cuda')
                             for a in (one_hot, seen, allowed, priority))
    stats = torch.empty((n, PROBES+1, 2, 4), device='cuda', dtype=torch.int64)
    picks = torch.empty((n, PROBES), device='cuda', dtype=torch.int64)
    split = torch.empty((n, PROBES+1), device='cuda', dtype=torch.int64)
    for step in range(PROBES+1):
        for lo in range(0, n, CHUNK):
            guard()
            sl = slice(lo, lo+CHUNK)
            hits = torch.mm(context[sl], x.T)
            a = _cuda_tier(hits[:, :old], 0, DEMOS+step, stats[sl, step, 0])
            b = _cuda_tier(hits[:, old:], old, DEMOS+step, stats[sl, step, 1])
            leaders = (hits == torch.maximum(a, b)[:, None]).to(torch.float32)
            del hits
            votes = torch.mm(leaders, x).reshape(-1, 64, 4).to(torch.int64)
            del leaders
            # Promote before squaring. Pair counts can exceed 32 bits.
            score = votes.sum(dim=2).square() - votes.square().sum(dim=2)
            split[sl, step] = ((score > 0) & mask[sl]).any(dim=1)
            if step < PROBES:
                rank = score*64 + tie[sl] if directed else tie[sl]
                picks[sl, step] = rank.masked_fill(~mask[sl], -1).argmax(dim=1)
        if step < PROBES:
            key = picks[:, step]
            answer = _array(ask(step, key.cpu().numpy().copy()), (n,), 4)
            address = 4*key + torch.from_numpy(answer).to('cuda')
            context.scatter_(1, address[:, None], 1.0)
            mask.scatter_(1, key[:, None], False)
    return tuple(a.cpu().numpy() for a in (stats, picks, split))


def trace(table, old_count, demos, values, available, order, ask,
          directed=True, torch=None, verify=False, guard=lambda: None, return_split=False):
    """Follow nine evidence prefixes, including the state before any checks.

    For each prefix and tier return the global first best ID, its mismatches,
    number of tied winners, and gap to the runner-up (25 for a singleton).
    The second array contains eight queried row IDs per book. If requested,
    the third array indicates whether any permitted unasked row distinguishes
    the current global leaders. Inputs and the oracle are never modified.
    """
    inputs = _inputs(table, old_count, demos, values, available, order)
    if torch is None:
        result = _cpu(inputs, ask, directed, guard)
    else:
        tape = []
        def observe(step, key):
            answer = _array(ask(step, key.copy()), key.shape, 4)
            tape.append((key, answer))
            return answer

        result = _cuda(inputs, observe, directed, torch, guard)
        if verify:
            def replay(step, key):
                np.testing.assert_array_equal(key, tape[step][0])
                return tape[step][1]

            for a, b in zip(result, _cpu(inputs, replay, directed, guard)):
                np.testing.assert_array_equal(a, b)
    return result if return_split else result[:2]
