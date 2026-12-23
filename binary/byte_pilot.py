"""Unscored CPU-only next-byte feasibility test. Run python binary/byte_pilot.py"""
from hashlib import sha256
import json
import numpy as np
import shared_sand as sand
import shared_tables as rules


SEED, TRAIN, TEST, SIDE, STEPS, SUFFIX = 15159300, 288, 16, 16, 8, 6
PIXELS = SIDE ** 2
ACTIONS = (-1, 1)


def prompts(boards):
    """One 257-byte prefix for each starting frame and possible action, left then right."""
    flat = boards.reshape(len(boards), PIXELS)
    return np.column_stack([np.tile(flat, (2, 1)), np.repeat(np.arange(2, dtype='u1'), len(flat))])


def examples():
    boards = sand.scenes(SEED, 73001, TRAIN, SIDE)
    labels = np.concatenate([sand.advance(boards, drift) for drift in ACTIONS]).reshape(-1, PIXELS)
    records = np.column_stack([prompts(boards), labels])
    if records.dtype != np.uint8 or records.shape != (2 * TRAIN, 2 * PIXELS + 1):
        raise ValueError('Unexpected serialized training record')
    return records


def spatial(prefix, command):
    """Known frame boundaries and raster geometry. No output byte needed as an input."""
    frame = prefix[:, :PIXELS].reshape(-1, SIDE, SIDE)
    x = sand.patches(frame)
    if command:
        x = np.column_stack([x, prefix[:, PIXELS].repeat(PIXELS)])
    return x


def train(method, records):
    targets = records[:, PIXELS+1:].ravel()
    if method == 'suffix':
        # Contexts of 1..6 preceding bytes. The windows end immediately before each target.
        previous = records[:, PIXELS+1-SUFFIX:-1]
        x = np.lib.stride_tricks.sliding_window_view(previous, SUFFIX, axis=1).reshape(-1, SUFFIX)
        groups = [tuple(range(i, SUFFIX)) for i in range(SUFFIX)]
    else:
        command = method == 'joint'
        x = spatial(records[:, :PIXELS+1], command)
        groups = [g+(9,) if command else g for g in sand.GROUPS]
    return rules.fit(x, targets, groups, alphabet=3, classes=256)


def predict(method, model, start):
    prefix = prompts(start)
    paths = np.empty((STEPS, len(prefix), PIXELS), dtype=np.uint8)
    for t, current in enumerate(paths):
        if method == 'suffix':
            # Autoregress inside the frame from the end of the input prefix.
            stream = np.empty((len(prefix), SUFFIX+PIXELS), dtype=np.uint8)
            stream[:, :SUFFIX] = prefix[:, -SUFFIX:]
            for i in range(PIXELS):
                stream[:, i+SUFFIX] = model.scores(stream[:, i:i+SUFFIX]).argmax(1)
            current[:] = stream[:, SUFFIX:]
        else:
            # These forecasts can be batched because every dependency precedes this frame.
            x = spatial(prefix, method == 'joint')
            current[:] = model.scores(x).argmax(1).reshape(current.shape)
        if current.max() > 2:
            raise ValueError('Predicted byte outside the visible palette')
        prefix[:, :PIXELS] = current
    if method == 'blind':
        np.testing.assert_array_equal(paths[:, :TEST], paths[:, TEST:])
    return paths.reshape(STEPS, 2*TEST, SIDE, SIDE)


def reference(start):
    answer = []
    for drift in ACTIONS:
        frame = start
        track = []
        for _ in range(STEPS):
            frame = sand.advance(frame, drift)
            track.append(frame)
        answer.append(np.stack(track))
    return np.concatenate(answer, axis=1)


def evaluate(predictions, truth, initial):
    diverge = truth[:, :TEST] != truth[:, TEST:]
    mask = np.tile(diverge, (1, 2, 1, 1))
    results = {}
    for name, path in predictions.items():
        hits = path == truth
        metric = sand.metrics(initial, path, truth)
        exact = hits.all(axis=(0, 2, 3))
        results[name] = dict(mean_change_iou=metric['change_iou'], final_change_iou=metric['final_change_iou'],
                             pooled_change_iou=float(sum(metric['by_board']['correct_changes'])/
                                                     sum(metric['by_board']['union'])),
                             both_paths_exact=int((exact[:TEST] & exact[TEST:]).sum()),
                             accuracy=metric['pixel_accuracy'], exact_paths=metric['exact_boards'],
                             correct_divergent_bytes=int(hits[mask].sum()),
                             divergent_accuracy=float(hits[mask].mean()),
                             correct_both=int((hits[:, :TEST] & hits[:, TEST:] & diverge).sum()))
    return dict(bytes=truth.size, divergent_pairs=int(diverge.sum()), divergent_bytes=int(mask.sum()),
                methods=results)


def run():
    records = examples()
    start = sand.scenes(SEED, 73002, TEST, SIDE)
    if set(map(bytes, records[:, :PIXELS])) & set(map(bytes, start)):
        raise ValueError('Overlapping training and test boards')
    initial = np.tile(start, (2, 1, 1))
    predictions = {'copy': np.broadcast_to(initial, (STEPS, *initial.shape))}
    sizes = {}
    for method in ('joint', 'blind', 'suffix'):
        model = train(method, records)
        sizes[method] = model.describe()['parameter_bytes']
        predictions[method] = predict(method, model, start)
        del model
    for path in predictions.values():
        path.setflags(write=False)
    frozen = {k: sha256(v.tobytes()).hexdigest() for k, v in predictions.items()}
    truth = reference(start)
    return dict(seed=SEED, train=TRAIN, test=TEST, steps=STEPS, side=SIDE, sizes=sizes, frozen=frozen,
                first=evaluate({k: v[:1] for k, v in predictions.items()}, truth[:1], initial),
                whole=evaluate(predictions, truth, initial))


if __name__ == '__main__':
    print(json.dumps(run(), allow_nan=False, indent=2))
