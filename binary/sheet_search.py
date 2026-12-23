"""Choose a three-cell formula from the learner's partial button tables.

D and E independently choose a button and two ordered inputs from A, B, C.
F chooses a button applied to D and E. All 54 * 54 * 6 programs compete.
The solver has access only to the supplied examples and observations.
"""
import numpy as np


UNKNOWN = 4
PROGRAMS = 54 * 54 * 6
CHUNK = 32


def _check(x, tail, maximum):
    a = np.asarray(x)
    if (a.ndim != len(tail) + 1 or a.shape[1:] != tail or a.dtype.kind not in 'iub'
            or (a.size and (a.min() < 0 or a.max() > maximum))):
        raise ValueError(f'Expected integer shape [N,{tail}] with values 0 through {maximum}')
    return np.ascontiguousarray(a, dtype=np.uint8)


def _cpu(table, rows, goal):
    result = np.empty((len(table), 3), dtype=np.int64)
    for lo in range(0, len(table), CHUNK):
        cut = slice(lo, lo + CHUNK)
        t, x = table[cut], rows[cut]
        n = len(t)
        # At each row the 54 possible leaf instructions need only nine
        # ordered pairs of inputs. D and E use the same set of instructions.
        inputs = (4*x[..., :, None] + x[..., None, :]).reshape(n, 16, 1, 9)
        leaves = np.take_along_axis(t.reshape(n, 1, 6, 16), inputs, axis=3)
        leaves = leaves.reshape(n, 16, 54)
        pairs = 5*leaves[..., :, None] + leaves[..., None, :]

        # For each possible (D,E), precompute the six final losses. A missing
        # argument propagates even when the button could happen to ignore it.
        padded = np.full((n, 5, 5, 6), UNKNOWN, dtype=np.uint8)
        padded[:, :4, :4] = t.transpose(0, 2, 3, 1)
        outputs = padded.reshape(n, 1, 25, 6)
        cost = (outputs != goal[cut, :, None, None]).astype(np.uint8) * 17
        cost = np.where(outputs == UNKNOWN, np.uint8(1), cost)
        idx = pairs + (25*np.arange(n*16, dtype=np.int32)).reshape(n, 16, 1, 1)
        loss = np.take(cost.reshape(-1, 6), idx, axis=0)
        scores = loss.sum(axis=1, dtype=np.int16).reshape(n, PROGRAMS)
        ids = scores.argmin(axis=1)
        best = scores[np.arange(n), ids]
        result[cut, 0] = ids
        result[cut, 1] = best
        result[cut, 2] = (scores == best[:, None]).sum(axis=1)
    return result


def _cuda(table, rows, goal, torch):
    if not torch.cuda.is_available():
        raise RuntimeError('Requested CUDA device is unavailable')
    result = torch.empty((len(table), 3), dtype=torch.int64, device='cuda')
    tables, examples, goals = (torch.from_numpy(a).to('cuda') for a in (table, rows, goal))
    offsets = (25*torch.arange(CHUNK*16, device='cuda')).reshape(CHUNK, 16, 1, 1)
    for lo in range(0, len(table), CHUNK):
        cut = slice(lo, lo + CHUNK)
        t, x = tables[cut], examples[cut]
        n = len(t)
        inputs = (4*x[..., :, None] + x[..., None, :]).reshape(n, 16, 1, 9).long()
        leaves = torch.gather(t.reshape(n, 1, 6, 16).expand(-1, 16, -1, -1),
                              3, inputs.expand(-1, -1, 6, -1)).reshape(n, 16, 54)
        pairs = 5*leaves[..., :, None] + leaves[..., None, :]
        padded = torch.full((n, 5, 5, 6), UNKNOWN, device='cuda', dtype=torch.uint8)
        padded[:, :4, :4] = t.permute(0, 2, 3, 1)
        outputs = padded.reshape(n, 1, 25, 6)
        cost = (outputs != goals[cut, :, None, None]).to(torch.uint8) * 17
        cost.masked_fill_(outputs == UNKNOWN, 1)
        idx = (pairs + offsets[:n]).reshape(-1)
        loss = torch.index_select(cost.reshape(-1, 6), 0, idx)
        scores = loss.reshape(n, 16, PROGRAMS).sum(dim=1, dtype=torch.int32)
        best, ids = scores.min(dim=1)
        result[cut, 0] = ids
        result[cut, 1] = best
        result[cut, 2] = (scores == best[:, None]).sum(dim=1, dtype=torch.int32)
    return result.cpu().numpy()


def _decode(result):
    ids, score, ties = result.T
    programs = np.empty((len(ids), 3, 3), dtype=np.int64)
    for k, leaf in enumerate((ids // (54*6), (ids // 6) % 54)):
        programs[:, k, 0] = leaf // 9
        programs[:, k, 1] = leaf // 3 % 3
        programs[:, k, 2] = leaf % 3
    programs[:, 2, 0] = ids % 6
    programs[:, 2, 1:] = (3, 4)
    stats = np.column_stack((score // 17, score % 17, ties))
    return programs, stats


def search(table, rows, goal, torch=None, verify=False):
    """Return programs [N,3,3] and (mistakes, unresolved, ties) [N,3].

    The score 17 * mistakes + unresolved gives priority to avoiding known
    mistakes, then to matching more of the 16 examples. Among ties choose
    the first program in lexicographic (D, E, F) order. Zero-based triples
    encode button, left cell, right cell. Table entries of 4 are unknown.
    """
    t = _check(table, (6, 4, 4), UNKNOWN)
    x = _check(rows, (16, 3), 3)
    y = _check(goal, (16,), 3)
    if not len(t) == len(x) == len(y):
        raise ValueError('Table and goal batches differ')
    if torch is None:
        result = _cpu(t, x, y)
    else:
        result = _cuda(t, x, y, torch)
        if verify:
            np.testing.assert_array_equal(result, _cpu(t, x, y))
    return _decode(result)
