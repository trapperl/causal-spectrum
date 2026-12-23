"""072. Learn either of two granular worlds from visible frame pairs."""
from base64 import b64encode
from hashlib import sha256
from math import sqrt
from statistics import mean, stdev

import numpy as np


# Training boards and side, evaluation boards and side, free forecast steps.
SIZES = {'smoke': (24, 12, 4, 24, 4),
         'pilot': (288, 16, 8, 64, 24),
         'full': (576, 16, 16, 64, 24)}
# Geometric contexts cover both axes symmetrically. No direction or clock input.
GROUPS = [tuple(range(9)), (0, 1, 3, 4), (1, 2, 4, 5),
          (3, 4, 6, 7), (4, 5, 7, 8), (1, 3, 4, 5, 7), (4,)]
SINGLES = [(i,) for i in range(9)]
LAWS = {'right': 1, 'left': -1}
EMPTY, GRAIN, WALL = 0, 1, 2


def _digest(a):
    return sha256(a.tobytes(order='C')).hexdigest()


def scenes(seed, stream, n, side):
    """Draw loose material, isolated obstacles and shelves inside a visible rim."""
    rng = np.random.default_rng([seed, stream])
    density = rng.integers(12, 46, (n, 1, 1))
    frame = (rng.integers(100, size=(n, side, side)) < density).astype(np.uint8)
    frame[rng.integers(100, size=frame.shape) < 3] = WALL
    for board in frame:
        for row in range(4, side - 1, 7):
            start = int(rng.integers(1, side // 2))
            stop = int(rng.integers(side // 2 + 1, side))
            board[row, start:stop] = WALL
    frame[:, [0, -1], :] = WALL
    frame[:, :, [0, -1]] = WALL
    return frame


def advance(frame, drift):
    """Reference only. Grains drop synchronously or move diagonally if blocked.

    A diagonal needs a free side cell too. This keeps it from competing with
    a vertical fall into the same place. Left and right use opposite drift.
    """
    if drift not in (-1, 1):
        raise ValueError('Expected a left or right drift')
    a = frame if drift == 1 else frame[:, :, ::-1]
    result = a.copy()
    grain = a[:, :-1] == GRAIN
    below = a[:, 1:] == EMPTY
    drop = grain & below
    slide = (grain[:, :, :-1] & ~below[:, :, :-1] & below[:, :, 1:]
             & (a[:, :-1, 1:] == EMPTY))
    result[:, :-1][drop] = EMPTY
    result[:, :-1, :-1][slide] = EMPTY
    result[:, 1:][drop] = GRAIN
    result[:, 1:, 1:][slide] = GRAIN
    return result if drift == 1 else result[:, :, ::-1].copy()


def patches(frame):
    """Read nine palette codes per pixel. Replicate the outermost visible cells."""
    padded = np.pad(frame, ((0, 0), (1, 1), (1, 1)), mode='edge')
    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))
    return windows.reshape(-1, 9)


def forecast(model, initial, steps):
    """After t=0 all nine readings come from the model, even the outer rim."""
    result = np.empty((steps, *initial.shape), dtype=np.uint8)
    frame = initial
    for t in range(steps):
        votes = model.scores(patches(frame))
        if votes.shape != (initial.size, 3) or votes.dtype != np.int64:
            raise ValueError('Expected three integer votes per cell')
        result[t] = votes.argmax(1).reshape(initial.shape)
        frame = result[t]
    result.setflags(write=False)
    return result


def _per_board(mask):
    return mask.sum(axis=(0, 2, 3), dtype=np.int64)


def _change_scores(initial, predicted, actual):
    changed, called = actual != initial, predicted != initial
    correct = _per_board((predicted == actual) & changed)
    union = _per_board(changed | called)
    if np.any(union == 0) or np.any(_per_board(changed) == 0):
        raise ValueError('No measured changes on an evaluation board')
    return correct, union, _per_board(changed)


def metrics(initial, predicted, actual):
    """Equal weight to each independently drawn test board in the primary score."""
    correct, union, changed = _change_scores(initial, predicted, actual)
    final, final_union, _ = _change_scores(initial, predicted[-1:], actual[-1:])
    same = predicted == actual
    totals = np.bincount(actual.ravel(), minlength=3)
    hits = np.bincount(actual[same], minlength=3)
    masses = (initial == GRAIN).sum((1, 2))
    drift = abs((predicted == GRAIN).sum((2, 3)) - masses)
    if np.any(totals == 0) or np.any(masses == 0):
        raise ValueError('A required material is absent')
    return dict(change_iou=float((correct / union).mean()),
                by_board=dict(correct_changes=correct.tolist(), union=union.tolist(),
                              actual_changes=changed.tolist()),
                final_change_iou=float((final / final_union).mean()),
                changed_accuracy=float(correct.sum() / changed.sum()),
                pixel_accuracy=float(same.mean()), macro_recall=float((hits / totals).mean()),
                correct_by_color=hits.tolist(), actual_by_color=totals.tolist(),
                relative_mass_error=float((drift / masses).mean()),
                exact_boards=int(same.all(axis=(0, 2, 3)).sum()))


def _gain(first, second):
    def scores(m):
        b = m['by_board']
        return np.asarray(b['correct_changes']) / np.asarray(b['union'])
    deltas = (scores(first) - scores(second)).tolist()
    gain, se = mean(deltas), stdev(deltas) / sqrt(len(deltas))
    return dict(gain=gain, se=se, supported=gain > 2 * se, adverse=gain < -2 * se)


def compare(results, scored):
    right, left = results['right'], results['left']
    controls = {key: _gain(right['joint'], right[key])
                for key in ('single', 'shuffled', 'persistence')}
    swap = dict(right=_gain(right['joint'], right['mirror']),
                left=_gain(left['mirror'], left['joint']))
    decision = None
    if scored:
        motion = (right['joint']['change_iou'] >= 0.60
                  and left['mirror']['change_iou'] >= 0.60
                  and all(v['supported'] for v in controls.values()))
        specific = all(v['supported'] for v in swap.values())
        decision = dict(motion=motion, law_specific=specific, passed=motion and specific)
    return dict(paired_vs_joint=controls, swap=swap, decision=decision)


def _pack(frame):
    """Four 2-bit palette codes per byte, row-major, first pixel in low bits."""
    flat = frame.reshape(-1, 4)
    data = flat[:, 0] | flat[:, 1] << 2 | flat[:, 2] << 4 | flat[:, 3] << 6
    return b64encode(data.tobytes()).decode('ascii')


def run(stage, seed, fit):
    n, size, count, side, steps = SIZES[stage]
    train = scenes(seed, 72001, n, size)
    initial = scenes(seed, 72002, count, side)
    x = patches(train)
    labels = {law: advance(train, drift).ravel() for law, drift in LAWS.items()}
    shuffled = np.random.default_rng([seed, 72003]).permutation(labels['right'])
    methods = {'joint': (GROUPS, labels['right']), 'single': (SINGLES, labels['right']),
               'shuffled': (GROUPS, shuffled), 'mirror': (GROUPS, labels['left'])}
    predictions = {}
    for name, (groups, y) in methods.items():
        model = fit(name, x, y, groups, 3, 3)
        predictions[name] = forecast(model, initial, steps)
        del model
    predictions['persistence'] = np.broadcast_to(initial, (steps, *initial.shape))
    # No test simulator calls until every forecast is complete and fingerprinted.
    frozen = {key: _digest(a) for key, a in predictions.items()}
    truth, results = {}, {}
    for law, drift in LAWS.items():
        path = np.empty((steps, *initial.shape), dtype=np.uint8)
        for t in range(steps):
            path[t] = advance(initial if t == 0 else path[t-1], drift)
        truth[law] = path
        results[law] = {key: metrics(initial, a, path) for key, a in predictions.items()}
    different = truth['right'] != truth['left']
    divergent = int(different.sum())
    if not divergent:
        raise ValueError('The test worlds never diverged')
    for law, path in truth.items():
        for key, a in predictions.items():
            results[law][key]['divergent_correct'] = int(((a == path) & different).sum())
    sample = dict(initial=_pack(initial[0]), encoding='base64_uint2_little',
                  board=0, steps=[t for t in (1, 4, 8, 16, 24) if t <= steps])
    for key, a in [('joint', predictions['joint']), ('right', truth['right'])]:
        sample[key] = [_pack(a[t-1, 0]) for t in sample['steps']]
    return dict(dataset='falling sand', train=len(x), test=initial.size * steps,
                train_boards=n, train_side=size, test_boards=count,
                test_side=side, steps=steps, divergent_cells=divergent,
                train_digest=_digest(train), initial_digest=_digest(initial),
                label_digests={k: _digest(v) for k, v in labels.items()},
                prediction_digests=frozen, truth_digests={k: _digest(v) for k, v in truth.items()},
                methods=results, sample=sample, **compare(results, stage == 'full'))
