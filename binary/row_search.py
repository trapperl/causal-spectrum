"""008. Predict with the first best recipe and measure support on each hidden row.

Query selection follows 006. Only tied leaders determine the next question.
The wider set within one mismatch supplies a second measure of agreement.
"""
import numpy as np

from bound_bank import library
from bound_search import CHUNK, DEMOS, PROBES, _array, _inputs


HIDDEN = 16


def _shapes(n):
    prefix = (n, PROBES+1)
    return dict(winner=prefix, best=prefix, count=prefix, near_count=prefix, split=prefix,
                votes=prefix+(HIDDEN,), near_votes=prefix+(HIDDEN,), pred=prefix+(HIDDEN,),
                picks=(n, PROBES))


def _cpu(inputs, hidden, ask, guard):
    table, _, demos, values, allowed, priority = inputs
    n = len(demos)
    allowed = allowed.copy()
    out = {k: np.empty(shape, np.int64) for k, shape in _shapes(n).items()}
    out['hidden'] = hidden
    rows = np.ascontiguousarray(table.T)
    misses = np.zeros((n, len(table)), np.uint8)
    columns = 4*np.arange(64, dtype=np.int64)
    for lo in range(0, n, CHUNK):
        guard()
        sl = slice(lo, lo+CHUNK)
        for j in range(DEMOS):
            misses[sl] += rows[demos[sl, j]] != values[sl, j, None]

    for step in range(PROBES+1):
        for i, errors in enumerate(misses):
            if i % CHUNK == 0:
                guard()
            winner = errors.argmin()
            best = int(errors[winner])
            ids = np.flatnonzero(errors == best)
            near = np.flatnonzero(errors <= best+1)
            hist = np.bincount((columns+table[ids]).ravel(), minlength=256).reshape(64, 4)
            pred = table[winner, hidden[i]]
            out['winner'][i, step] = winner
            out['best'][i, step] = best
            out['count'][i, step] = len(ids)
            out['near_count'][i, step] = len(near)
            out['pred'][i, step] = pred
            out['votes'][i, step] = hist[hidden[i], pred]
            out['near_votes'][i, step] = (table[near[:, None], hidden[i]] == pred).sum(axis=0)
            score = len(ids)**2 - (hist*hist).sum(axis=1)
            out['split'][i, step] = ((score > 0) & allowed[i]).any()
            if step < PROBES:
                rank = score*64 + priority[i]
                out['picks'][i, step] = np.where(allowed[i], rank, -1).argmax()
        if step < PROBES:
            key = out['picks'][:, step]
            answer = ask(step, key)
            allowed[np.arange(n), key] = False
            for lo in range(0, n, CHUNK):
                guard()
                sl = slice(lo, lo+CHUNK)
                misses[sl] += rows[key[sl]] != answer[sl, None]
    return out


def _cuda(inputs, hidden, ask, torch, guard):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    table, _, demos, values, allowed, priority = inputs
    n = len(demos)
    # Binary factors give integer sums up to 24 matches or 80,000 votes.
    # Both fit exactly in float32. Pair counts require int64 before squaring.
    one_hot = np.zeros((len(table), 256), np.float32)
    one_hot[np.arange(len(table))[:, None], 4*np.arange(64)+table] = 1
    seen = np.zeros((n, 256), np.float32)
    seen[np.arange(n)[:, None], 4*demos+values] = 1
    x, context, mask, tie, bank, target = (torch.from_numpy(a).to('cuda') for a in
                                        (one_hot, seen, allowed, priority, table, hidden))
    out = {k: torch.empty(shape, dtype=torch.int64, device='cuda')
           for k, shape in _shapes(n).items()}
    out['hidden'] = target
    for step in range(PROBES+1):
        for lo in range(0, n, CHUNK):
            guard()
            sl = slice(lo, lo+CHUNK)
            hits = torch.mm(context[sl], x.T)
            top, winner = hits.max(dim=1)
            out['winner'][sl, step] = winner
            out['best'][sl, step] = DEMOS+step-top.to(torch.int64)
            pred = bank[winner[:, None], target[sl]].to(torch.int64)
            out['pred'][sl, step] = pred
            address = 4*target[sl]+pred
            for gap, name in ((0, ''), (1, 'near_')):
                members = (hits >= top[:, None]-gap).to(torch.float32)
                hist = torch.mm(members, x).to(torch.int64)
                del members
                out[name+'votes'][sl, step] = hist.gather(1, address)
                count = hist[:, :4].sum(dim=1)  # each member votes once on row 0
                out[name+'count'][sl, step] = count
                if gap == 0:
                    score = count[:, None].square() - hist.reshape(-1, 64, 4).square().sum(dim=2)
            del hits
            out['split'][sl, step] = ((score > 0) & mask[sl]).any(dim=1)
            if step < PROBES:
                rank = score*64 + tie[sl]
                out['picks'][sl, step] = rank.masked_fill(~mask[sl], -1).argmax(dim=1)
        if step < PROBES:
            key = out['picks'][:, step]
            answer = ask(step, key.cpu().numpy())
            address = 4*key + torch.from_numpy(answer).to('cuda')
            context.scatter_(1, address[:, None], 1.0)
            mask.scatter_(1, key[:, None], False)
    return {k: a.cpu().numpy() for k, a in out.items()}


def trace(public, torch=None, verify=False, guard=lambda: None):
    """Return integer statistics for the demonstrations and eight paid prefixes.

    The hidden columns are ordered by row ID. Both vote counts refer to the
    prediction of the first global winner, even if another value is more common.
    Verification replays the paid answer tape without requesting more values.
    """
    guard()
    n = len(public['demos'])
    ix = np.arange(n)
    demos = _array(public['demos'], (n, DEMOS), 64)
    available = _array(public['available'], (n, 64), 2, bool)
    if (available.sum(axis=1) != 64-HIDDEN).any() or not available[ix[:, None], demos].all():
        raise ValueError('Expected 48 available rows including all demonstrations')
    hidden = np.nonzero(~available)[1].reshape(n, HIDDEN).astype(np.int64)
    observed = public['observed']
    if observed.shape != (n, 64):
        raise ValueError('Expected a 64-column response table')
    values = observed[ix[:, None], demos]
    inputs = _inputs(*library(), demos, values, available, public['order'])
    remaining = inputs[4].copy()
    tape = []

    def ask(step, key):
        if not remaining[ix, key].all():
            raise AssertionError('Unavailable or repeated question')
        remaining[ix, key] = False
        answer = _array(observed[ix, key], (n,), 4)
        if torch is not None and verify:
            tape.append((key.copy(), answer))
        return answer

    if torch is None:
        return _cpu(inputs, hidden, ask, guard)
    result = _cuda(inputs, hidden, ask, torch, guard)
    if verify:
        def replay(step, key):
            np.testing.assert_array_equal(key, tape[step][0])
            return tape[step][1]

        for k, a in _cpu(inputs, hidden, replay, guard).items():
            np.testing.assert_array_equal(result[k], a, err_msg=k, strict=True)
    return result
