"""075. Learn which prior raster bytes predict a paired, command-driven sand world."""
from hashlib import sha256
import numpy as np

import shared_sand as sand


N = 256  # Last candidate is the command.
CHUNK = 32768
# Training boards, test boards, rollout length, square side. Two plans per board.
SIZES = {'smoke': (8, 4, 8, 64), 'pilot': (128, 8, 12, 16),
         'full': (128, 32, 32, 64)}


def hand(side):
    # Used by the reference control and post-discovery recovery check.
    offsets = (0, -side, side, -1, 1, side-1, side+1, -side+1, -side-1)
    cells = tuple(k + N//2 for k in offsets)
    return cells[:3] + (N,) + cells[3:]


def _digest(a):
    return sha256(a.tobytes()).hexdigest()


def candidates(frame, command):
    """Read a window from the previous frame circularly, relative to each output address.

    Column k reads byte (index+k-128) mod frame length. Final column
    repeats the new command. No output byte from this step enters any row.
    """
    flat = frame.reshape(len(frame), -1)
    wrapped = np.pad(flat, ((0, 0), (N//2, N//2-1)), mode='wrap')
    rows = np.empty((*flat.shape, N+1), dtype=np.uint8)
    rows[:, :, :N] = np.lib.stride_tricks.sliding_window_view(wrapped, N, axis=1)
    rows[:, :, N] = command[:, None]
    return rows.reshape(-1, N+1)


def training(seed, count, side):
    boards = sand.scenes(seed, 75001, count, side)
    frame = np.repeat(boards, 2, axis=0)
    command = np.tile(np.array([0, 1], np.uint8), count)
    target = np.stack([sand.advance(boards, d) for d in (-1, 1)], axis=1)
    return candidates(frame, command), target.ravel(), boards


def plans(seed, count, steps):
    """Two opposite commands from the same state. Each two-step pair switches."""
    rng = np.random.default_rng([seed, 75003])
    first = rng.integers(2, size=(steps//2, count), dtype=np.uint8)
    a = np.stack([first, 1-first], axis=1).reshape(steps, count)
    return np.stack([a, 1-a], axis=2).reshape(steps, 2*count)


def reference(start, actions):
    frame = start
    truth = []
    for command in actions:
        frame = np.where(command[:, None, None], sand.advance(frame, 1), sand.advance(frame, -1))
        truth.append(frame)
    return np.stack(truth)


def measures(predicted, truth, start):
    """Pair both branches within each original board before computing uncertainty."""
    count = len(start)//2
    steps = len(truth)

    def paired(mask):
        return mask.reshape(steps, count, -1).sum((0, 2))

    different = truth[:, ::2] != truth[:, 1::2]
    divergent = different.sum((0, 2, 3))
    matches = predicted == truth
    good = paired(matches & np.repeat(different, 2, axis=1))
    both = (matches[:, ::2] & matches[:, 1::2] & different).sum((0, 2, 3))
    changed = truth != start
    intersection = paired(matches & changed)
    union = paired(changed | (predicted != start))
    if (divergent == 0).any() or (union == 0).any():
        raise ValueError('Empty paired sand comparison')
    masses = (start == sand.GRAIN).sum((1, 2))
    if (masses == 0).any():
        raise ValueError('Empty initial board')
    drift = np.abs((predicted == sand.GRAIN).sum((2, 3)) - masses)
    exact = matches.all(axis=(0, 2, 3)).reshape(count, 2)
    return dict(change_iou=float((intersection/union).mean()),
                divergent_accuracy=float((good/(2*divergent)).mean()),
                pixel_accuracy=float(matches.mean()), exact_paths=int(exact.sum()),
                exact_pairs=int(exact.all(axis=1).sum()),
                relative_mass_error=float((drift/masses).mean()),
                by_board=dict(intersection=intersection.tolist(), union=union.tolist(),
                              divergent_pairs=divergent.tolist(), hits=good.tolist(),
                              both_correct=both.tolist()))


def compare(methods, offsets, scored):
    def values(name, field):
        row = methods[name]['by_board']
        if field == 'change_iou':
            return np.asarray(row['intersection']) / np.asarray(row['union'])
        return np.asarray(row['hits']) / (2*np.asarray(row['divergent_pairs']))

    pairs = {}
    for name in ('hand', 'blind', 'random', 'copy'):
        pairs[name] = {}
        for field in ('change_iou', 'divergent_accuracy'):
            d = values('learned', field) - values(name, field)
            gain, se = float(d.mean()), float(d.std(ddof=1)/np.sqrt(len(d)))
            pairs[name][field] = dict(gain=gain, se=se, supported=gain > 2*se,
                                      adverse=gain < -2*se)
    decision = None
    if scored:
        motion = (methods['learned']['change_iou'] >= 0.60
                  and all(pairs[name]['change_iou']['supported'] for name in ('random', 'copy')))
        action = (N in offsets and methods['learned']['divergent_accuracy'] >= 0.75
                  and pairs['blind']['divergent_accuracy']['supported'])
        decision = dict(motion=motion, action=action, passed=motion and action)
    return dict(paired_vs_learned=pairs, decision=decision)


def forecast(model, initial, actions):
    path = np.empty((len(actions), *initial.shape), dtype=np.uint8)
    frame = initial
    for i, command in enumerate(actions):
        x = candidates(frame, command)
        frame = path[i]
        for j in range(0, len(x), CHUNK):
            query = x[j:j+CHUNK]
            out = model.predict(query)
            if out.shape != (len(query),) or out.dtype != np.uint8:
                raise ValueError('Expected byte predictions')
            frame.reshape(-1)[j:j+len(query)] = out
        if frame.max() > 2:
            raise ValueError('Byte outside the training palette')
    path.setflags(write=False)
    return path


def _groups(offsets):
    return [tuple(offsets[:width]) for width in range(1, len(offsets)+1)]


def run(stage, seed, fit, select):
    n, count, steps, side = SIZES[stage]
    pixels = side**2
    x, y, boards = training(seed, n, side)
    # Address pairs stay together, so discovery can see both outcomes of an action.
    indices = np.random.default_rng([seed, 75005]).choice(n*pixels, 4096, replace=False)
    first = (indices//pixels)*(2*pixels) + indices%pixels
    rows = np.stack([first, first+pixels], axis=1).ravel()
    offsets = tuple(map(int, select(x[rows], y[rows], 10, seed)))
    if (len(set(offsets)) != 10 or len(offsets) != 10
            or not 0 <= min(offsets) <= max(offsets) <= N):
        raise ValueError('Invalid discovered offsets')
    # Keep the action at its selected rank. Randomize only the other addresses.
    perm = np.random.default_rng([seed, 75004]).permutation(N)
    random = tuple(int(perm[k]) if k != N else N for k in offsets)
    layouts = dict(learned=offsets, random=random, hand=hand(side),
                   blind=tuple(k for k in offsets if k != N))

    test = sand.scenes(seed, 75002, count, side)
    if set(map(bytes, boards)).intersection(map(bytes, test)):
        raise ValueError('Training/test board overlap')
    initial = np.repeat(test, 2, axis=0)
    actions = plans(seed, count, steps)
    paths = {'copy': np.broadcast_to(initial, (steps, *initial.shape))}
    for name, group in layouts.items():
        model = fit(name, x, y, _groups(group), 3)
        paths[name] = forecast(model, initial, actions)
        del model
    if not np.array_equal(paths['blind'][:, ::2], paths['blind'][:, 1::2]):
        raise ValueError('Blind forecast distinguishes plans')
    frozen = {name: _digest(p) for name, p in paths.items()}
    truth = reference(initial, actions)
    methods = {name: measures(p, truth, initial) for name, p in paths.items()}
    sample = dict(board=0, initial=sand._pack(initial[0]), plans=actions[:, :2].T.tolist(),
                  steps=[t for t in (1, 4, 8, 16, 32) if t <= steps])
    for name, path in [('learned', paths['learned']), ('truth', truth)]:
        sample[name] = [[sand._pack(path[t-1, branch]) for t in sample['steps']]
                        for branch in (0, 1)]
    return dict(train=len(y), test=truth.size, train_boards=n, test_boards=count,
                side=side, steps=steps, offsets=list(offsets), discovery_rows=len(rows),
                random_offsets=list(random), hand_offsets=list(hand(side)),
                spatial_hits=len(set(offsets).intersection(hand(side))-{N}), action_selected=N in offsets,
                train_sha256=_digest(boards), labels_sha256=_digest(y),
                test_sha256=_digest(test), actions_sha256=_digest(actions),
                prediction_sha256=frozen, truth_sha256=_digest(truth), sample=sample,
                methods=methods, **compare(methods, offsets, stage == 'full'))
