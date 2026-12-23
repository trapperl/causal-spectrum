"""Count first and sustained recovery without discarding failed episodes."""
import numpy as np


def summary(ok):
    """Score rows starting in the same condition, including time zero.

    'stable' records the start of the last unbroken run of correct states
    reaching the end of observation. It makes no claim about later states.
    """
    ok = np.asarray(ok)
    if ok.ndim != 2 or not ok.size or ok.dtype.kind != 'b':
        raise ValueError('Expected a nonempty Boolean episode-by-time matrix')
    if not (ok[:, 0] == ok[0, 0]).all():
        raise ValueError('Score initially correct and incorrect episodes separately')
    result = dict(n=len(ok), right=ok.sum(axis=0).tolist(),
                  ever_wrong=int((~ok.all(axis=1)).sum()),
                  final_wrong=int((~ok[:, -1]).sum()),
                  never_right=int((~ok.any(axis=1)).sum()))
    if not ok[0, 0]:
        # Cumulative counts avoid assigning any time to rows that never recover.
        reached = np.logical_or.accumulate(ok, axis=1).sum(axis=0)
        maintained = np.logical_and.accumulate(ok[:, ::-1], axis=1).sum(axis=0)[::-1]
        lapses = ok[:, :-1] & ~ok[:, 1:]
        result.update(first=np.diff(reached, prepend=0).tolist(),
                      stable=np.diff(maintained, prepend=0).tolist(),
                      relapsed=int(lapses.any(axis=1).sum()))
    return result


def _validate(row):
    keys = {'n', 'right', 'ever_wrong', 'final_wrong', 'never_right'}
    if not isinstance(row, dict) or set(row) not in (keys, keys | {'first', 'stable', 'relapsed'}):
        raise ValueError('Unexpected summary fields')
    n, right = row['n'], row['right']
    if type(n) is not int or n < 1 or not isinstance(right, list) or not right:
        raise ValueError('Empty or invalid summary')
    for name, value in row.items():
        if name in ('right', 'first', 'stable'):
            if not isinstance(value, list) or len(value) != len(right):
                raise ValueError('Inconsistent timeline')
        else:
            value = [value]
        if any(type(v) is not int or not 0 <= v <= n for v in value):
            raise ValueError('Invalid count')
    if right[-1] + row['final_wrong'] != n or row['ever_wrong'] < n - min(right):
        raise ValueError('Inconsistent error counts')
    if 'first' in row:
        if (right[0] or row['first'][0] or row['stable'][0] or row['ever_wrong'] != n
                or sum(row['first']) + row['never_right'] != n
                or sum(row['stable']) != right[-1] or row['relapsed'] > sum(row['first'])):
            raise ValueError('Inconsistent recovery counts')
    elif right[0] != n or row['never_right']:
        raise ValueError('Incorrect initial condition')


def merge(a, b):
    """Return fresh aggregate counts. An empty dict initializes the accumulator."""
    _validate(b)
    if isinstance(a, dict) and not a:
        return {k: v.copy() if isinstance(v, list) else v for k, v in b.items()}
    _validate(a)
    if a.keys() != b.keys() or len(a['right']) != len(b['right']):
        raise ValueError('Different initial conditions or observation periods')
    return {k: [x + y for x, y in zip(a[k], v)] if isinstance(v, list) else a[k] + v
            for k, v in b.items()}
