"""159. An identical standalone on-disk format for all eight matched maps."""

from struct import Struct

import distill158_data as data
import distill158_deploy as base
from distill158_deploy import require

MATCHED = ('protect', 'mean', 'ward', 'direct_protect', 'direct_mean',
           'direct_ward', 'greedy', 'shuffle')
ARMS = MATCHED + ('U', 'prior')
ROW = Struct('<16I')
META = dict(features=[8, 9, 13, 16, 19, 22, 26, 27], endian='little',
            route_bytes=1, fallback=255, rows=17, count_bytes=4)


def store(directory, name, model):
    route, rows = model
    k = len(rows) - 1
    require(name in ARMS and len(route) == 256 and k > 0, 'invalid student')
    require(all(type(i) is int and 0 <= i <= k for i in route), 'invalid route')
    require(set(range(k)).issubset(route), 'empty group')
    require(all(len(row) == 16 and all(type(v) is int and 1 <= v < 2**32 for v in row)
                for row in rows), 'joint counts out of range')
    if name not in MATCHED:
        return base.store_table(directory, name, model)
    require(k <= 16, 'too many roles')
    # Unused slots on a short map are unreachable. The verdict still records
    # its actual number of groups and withholds the affected comparison.
    blob = bytes(255 if r == k else r for r in route)
    blob += b''.join(ROW.pack(*row) for row in rows[:-1])
    blob += bytes((16-k) * ROW.size) + ROW.pack(*rows[-1])
    require(len(blob) == 1344, 'payload mismatch')
    return base.save(directory, name, META, blob)


def predict(directory, models, masked, addresses):
    """Re-load all predictors from their own two files before evaluation."""
    storage = {key: store(directory, key, models[key]) for key in ARMS}
    require(len({(directory / key / 'format.json').read_bytes() for key in MATCHED}) == 1,
            'unequal metadata')
    predictions, times = base.measure(directory, ARMS, masked)
    alternate = data.masked(masked, invert=True)
    for name, (route, rows) in models.items():
        expected = [tuple(rows[route[u]]) for u in addresses]
        require(predictions[name] == expected == base.restore(directory / name)(alternate),
                'hidden pixel or serialized predictor mismatch')
    return predictions, storage, times


def checks(directory):
    """Exercise all 256 routes, fallback, relabeling and a short map."""
    directory.mkdir()
    raw = bytearray(256 * 4096)
    for u in range(256):
        for bit, tile in enumerate(META['features']):
            row, col = divmod(tile, 6)
            if (u >> bit) & 1:
                raw[4096*u + 64*(20 + 4*row) + 4 + 4*col] = 1
    addresses = data.addresses(raw)
    require(addresses[::2] == list(range(256)), 'address fixture')
    tables = {}
    for i, name in enumerate(ARMS):
        k = 256 if name == 'U' else 1 if name == 'prior' else 16
        rows = [tuple([v + 1] * 16) for v in range(k)] + [(70001,) * 16]
        route = [u % k for u in range(256)]
        if k == 16:
            # Rotate group IDs without changing forecasts. Address 255 is unseen.
            route = [(u + i) % k for u in range(255)] + [k]
            rows = [rows[(r-i) % k] for r in range(k)] + [rows[-1]]
        tables[name] = route, rows
    pred, sizes, _ = predict(directory, tables, bytes(raw), addresses)
    require(all(pred[x] == pred['protect'] and sizes[x]['payload'] == 1344
                for x in MATCHED), 'unequal budgets or relabeling changed answers')
    require(pred['U'][-2][0] == 256 and pred['protect'][-2][0] == 70001, 'fallback')
    short = directory / 'short'
    short.mkdir()
    store(short, 'protect', ([0] + [1] * 255, [(1,) * 16, (2,) * 16]))
    require(base.restore(short / 'protect')(raw)[2][0] == 2, 'short map fallback')
    try:
        store(short, 'mean', ([0] * 256, [(2**32,) * 16, (1,) * 16]))
    except ValueError:
        return
    raise AssertionError('count overflow accepted')
