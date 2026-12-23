"""Learn binary response tables by grouping examples in matching contexts.

Only observed input and response arrays enter fit. No simulator or named gates.
"""
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from bitmotion import signature


def binary_array(x):
    x = np.asarray(x)
    if x.dtype.kind not in 'iub' or x.ndim != 2 or not x.size or not np.isin(x, [0, 1]).all():
        raise ValueError('Expected a nonempty binary matrix')
    return x.astype(np.uint8, copy=False)


def masks(x):
    # Reuse the motion learner's packed signatures. Use a shared mask for
    # the data rows so padding bits never count toward zero observations.
    return [int.from_bytes(row, 'big') for row in signature(x[:, :, None])]


def partition(all_rows, columns, keys):
    cells = [all_rows]
    for j in keys:
        bits = columns[j]
        cells = [group for cell in cells for group in (cell & ~bits, cell & bits)]
    return cells


def fit(x, y, width=3, mode='exact'):
    """Return all equally good minimal explanations for each response bit.

    A table cell receives -1 when unobserved or tied. In exact mode a
    contradictory cell eliminates the candidate. In robust mode the cost
    is twice the number of training mistakes plus the number of cells.
    """
    x, y = binary_array(x), binary_array(y)
    if len(x) != len(y) or mode not in ('exact', 'robust') or not 0 <= width <= x.shape[1]:
        raise ValueError('Invalid dimensions, mode or limit')
    columns, outputs = masks(x), masks(y)
    all_rows = masks(np.ones((len(x), 1), dtype=np.uint8))[0]
    choices = [[] for _ in outputs]
    best = [None] * len(outputs)
    for size in range(width + 1):
        eligible = [j for j, score in enumerate(best) if score is None or score >= (1 << size)]
        if not eligible:
            break
        for keys in combinations(range(x.shape[1]), size):
            cells = partition(all_rows, columns, keys)
            for j in eligible:
                selected = outputs[j]
                error, table = 0, []
                for cell in cells:
                    ones = (cell & selected).bit_count()
                    zeros = cell.bit_count() - ones
                    error += min(ones, zeros)
                    if mode == 'exact' and error:
                        break
                    table.append(-1 if ones == zeros else int(ones > zeros))
                else:
                    cost = len(cells) + 2 * error
                    if best[j] is None or cost < best[j]:
                        choices[j] = []
                        best[j] = cost
                    if best[j] == cost:
                        choices[j].append([list(keys), table])
    return dict(inputs=x.shape[1], rules=choices)


def predict(model, x):
    """Return 0, 1 or -1 (insufficient evidence or competing rules disagree)."""
    x = binary_array(x)
    if x.shape[1] != model['inputs']:
        raise ValueError('Input width changed')
    result = np.full((len(x), len(model['rules'])), -1, dtype=np.int8)
    for column, choices in enumerate(model['rules']):
        for index, (keys, table) in enumerate(choices):
            code = np.zeros(len(x), dtype=np.int32)
            for j in keys:
                code = (code << 1) | x[:, j]
            values = np.asarray(table, dtype=np.int8)[code]
            if index == 0:
                result[:, column] = values
            else:
                result[values != result[:, column], column] = -1
    return result


def advance(bank, state, actions, distractors):
    """Forecast one step. Stop a trajectory if any previous bit was unresolved."""
    state = np.asarray(state)
    actions = np.asarray(actions)
    distractors = np.asarray(distractors)
    if (actions.ndim != 1 or actions.dtype.kind not in 'iu' or
            (actions < 0).any() or (actions >= len(bank)).any()):
        raise ValueError('Invalid action')
    if (state.ndim != 2 or distractors.ndim != 2 or len(actions) != len(state)
            or len(distractors) != len(state)):
        raise ValueError('Batch sizes differ')
    out = np.full(state.shape, -1, dtype=np.int8)
    for action in np.unique(actions):
        index = (actions == action) & (state >= 0).all(1)
        if index.any():
            x = np.column_stack([state[index], distractors[index]])
            out[index] = predict(bank[int(action)], x)
    return out


def save(path, bank):
    Path(path).write_text(json.dumps(bank, separators=(',', ':'), allow_nan=False)+'\n')


def load(path):
    return json.loads(Path(path).read_text())
