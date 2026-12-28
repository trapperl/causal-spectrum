"""Deployment images and matched, single-batch CPU measurements for 158."""

import json
from itertools import combinations
from struct import Struct
from time import perf_counter_ns as clock

import distill158_data as data

PRIMARY = ('protect', 'mean', 'ward')
RECORD = Struct('<IB')
PAIRS = tuple(combinations(range(4), 2))
# All four outcomes for each of six questions. First bit of each pair is low.
BINS = tuple(tuple(k for k in range(16) if ((k >> i & 1) | (k >> j & 1) << 1) == c)
             for i, j in PAIRS for c in range(4))
COMMON = dict(format=1, input='64x64 gray u8, row-major', windows=[[20, 4], [20, 36]],
              mirror_second=True, tiles='6x6 of 4x4, left sum > right sum',
              hidden=[14, 15, 20, 21], pair_order=PAIRS, bit_order='row-major, first low')


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def save(directory, name, meta, blob):
    # No training keys, teacher records or other models in a student's files.
    meta_bytes = json.dumps({**COMMON, **meta}, sort_keys=True, separators=(',', ':')).encode()
    p = directory / name
    p.mkdir()
    (p / 'format.json').write_bytes(meta_bytes)
    (p / 'model.bin').write_bytes(blob)
    return dict(payload=len(blob), metadata=len(meta_bytes), runtime_index=0,
                total=len(blob) + len(meta_bytes))


def store_bank(directory, words, actual):
    require(len(words) == len(actual) >= 31, 'teacher size')
    blob = b''.join(RECORD.pack(w, a) for w, a in zip(words, actual))
    return save(directory, 'teacher',
                dict(features='all visible', record='u32le,u8 in tie order',
                     metric='Hamming', k=31, pseudocount=1), blob)


def store_table(directory, name, model):
    route, rows = model
    last = len(rows) - 1
    require(len(route) == 256 and all(0 <= r <= last for r in route), 'route')
    require(all(len(row) == 16 and min(row) >= 0 and sum(row) for row in rows), 'table')
    rw = 1 if last <= 255 else 2
    flag = (1 << (8 * rw)) - 1
    kw = max(1, (max(map(max, rows)).bit_length() + 7) // 8)
    if name in PRIMARY:
        require(last == 16 and kw <= 4, 'primary size or count overflow')
        kw = 4
    blob = b''.join((flag if r == last else r).to_bytes(rw, 'little') for r in route)
    blob += b''.join(k.to_bytes(kw, 'little') for row in rows for k in row)
    if name in PRIMARY:
        require(len(blob) == 1344, 'primary payload')
    return save(directory, name,
                dict(features=[8, 9, 13, 16, 19, 22, 26, 27], endian='little',
                     route_bytes=rw, fallback=flag, rows=last + 1, count_bytes=kw), blob)


def restore(directory):
    """Construct a predictor from just its own two files and the fixed algorithm."""
    meta = json.loads((directory / 'format.json').read_bytes())
    blob = (directory / 'model.bin').read_bytes()
    if 'record' in meta:
        bank = data.prepared(*zip(*RECORD.iter_unpack(blob)))
        return lambda raw: bank(data.words(raw))
    rw, kw = meta['route_bytes'], meta['count_bytes']
    require(len(blob) == 256 * rw + meta['rows'] * 16 * kw, 'truncated table')
    route = tuple(int.from_bytes(blob[i:i+rw], 'little') for i in range(0, 256 * rw, rw))
    cells = tuple(int.from_bytes(blob[i:i+kw], 'little') for i in range(256 * rw, len(blob), kw))
    rows = tuple(cells[i:i+16] for i in range(0, len(cells), 16))
    route = tuple(-1 if r == meta['fallback'] else r for r in route)
    require(all(-1 <= r < len(rows) - 1 for r in route), 'corrupt route')

    def predict(raw):
        return [rows[route[a]] for a in data.addresses(raw)]
    return predict


def readout(predict, raw):
    # Joint counts, common denominator and all 24 marginal numerators.
    joint = predict(raw)
    return joint, [(sum(row), tuple(row[a] + row[b] + row[c] + row[d]
                                    for a, b, c, d in BINS)) for row in joint]


def measure(directory, names, raw):
    """One warm-up, seven timed passes, alternating forward and reverse order."""
    models = {name: restore(directory / name) for name in names}
    predictions = {}
    timings = {name: [] for name in names}
    n = 2 * (len(raw) // 4096)
    for name, predict in models.items():
        predictions[name] = readout(predict, raw)[0]
        require(len(predictions[name]) == n, 'window count')
    for lap in range(7):
        for name in names[::1 if lap % 2 == 0 else -1]:
            t = clock()
            output = readout(models[name], raw)
            dt = clock() - t
            require(output[0] == predictions[name], 'unstable deployment')
            timings[name].append(dt)
            del output
    med = {k: (sorted(v)[3] + n // 2) // n for k, v in timings.items()}
    return predictions, dict(batch_windows=n, passes_ns=timings, median_ns_per_window=med)


def checks(directory):
    require(len(BINS) == 24 and all(len(x) == 4 for x in BINS), 'marginal size')
    for c, (i, j) in enumerate(PAIRS):
        for k in range(16):
            require([k in b for b in BINS[4*c:4*c+4]] ==
                    [int(f'{k:04b}'[::-1][j] + f'{k:04b}'[::-1][i], 2) == x
                     for x in range(4)], 'pair order')
    raw = bytes(4096)
    rows = [(x,) * 16 for x in range(1, 18)]
    sizes = store_table(directory, 'protect', ([16] * 256, rows))
    require(sizes['payload'] == 1344 and restore(directory / 'protect')(raw) ==
            [rows[-1]] * 2, 'fallback round trip')
    rows[0] = (1 << 32,) * 16
    try:
        store_table(directory, 'ward', ([0] * 256, rows))
    except ValueError:
        return
    raise AssertionError('accepted 32-bit overflow')
