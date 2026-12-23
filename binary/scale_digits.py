"""076. Train on axial shifts, then test unseen diagonal combinations on MNIST."""
from base64 import b64decode, b64encode
from hashlib import sha256
from math import sqrt

import numpy as np

import lag_digits
import shared_digits as idx
from shared_audit import _check, _close


# Offsets are (row, column) in the original coordinate system. All shifts zero-fill.
AXIAL = {'clean': (0, 0), 'right': (0, 1), 'left': (0, -1), 'up': (-1, 0), 'down': (1, 0)}
DIAGONAL = {'up_left': (-1, -1), 'up_right': (-1, 1),
            'down_left': (1, -1), 'down_right': (1, 1)}
VIEWS = {**AXIAL, **DIAGONAL}
METHODS = {'baseline': 1, 'repeated': 5, 'augmented': 5}
SIZES = lag_digits.SIZES
# results/073-byte-digits/summary.json, learned tables and both prediction streams.
BASE_SEED = 17300000
BASE_MODEL = '4807c1f094e315d8d1184cefb276a072fc73cf0f820c918b79bcef91a3ccb13b'
BASE_PRED = dict(clean='960d01e726b29fb184080b25ab7f32657de36cdfb8dc77b7828f2c18769b1e7a',
                 right='413e74a50edbdeb77d1deb53d2d8c42cc656c24a176e156032d3838008a4ae6e')


def _shift(x, dy, dx):
    src = x.reshape(-1, 28, 28)
    dst = np.zeros_like(src)
    dst[:, max(0, dy):28+min(0, dy), max(0, dx):28+min(0, dx)] = (
        src[:, max(0, -dy):28-max(0, dy), max(0, -dx):28-max(0, dx)])
    return dst.reshape(-1, 784)


def _training(name, x, y):
    if name == 'baseline':
        return x, y
    # Repeat each image equally often to isolate the effect of increased row counts
    # on the shared voter's shrinkage. The two larger fits have identical labels.
    images = np.empty((5, *x.shape), dtype=np.uint8)
    for block, offset in zip(images, AXIAL.values(), strict=True):
        block[:] = x if name == 'repeated' else _shift(x, *offset)
    return images.reshape(-1, 784), np.tile(y, 5)


def _forecast(ex, name, groups, x, y, queries):
    images, labels = _training(name, x, y)
    model = ex.fit(name, images, labels, groups, 2)
    predictions = {}
    for view, offset in VIEWS.items():
        answer = model.predict(_shift(queries, *offset))
        _check(answer.shape == (len(queries),) and answer.dtype == np.uint8 and answer.max() < 10,
               'digit predictions')
        predictions[view] = answer.copy()
    return predictions


def _metrics(hits):
    # Each entry is a vector indexed by source image, including the average
    # across its four diagonal shifts. The four views are correlated.
    scores = dict(hits)
    scores['axial'] = np.mean([hits[v] for v in AXIAL if v != 'clean'], axis=0)
    scores['diagonal'] = np.mean([hits[v] for v in DIAGONAL], axis=0)
    scores['all_nine'] = np.logical_and.reduce(list(hits.values()))
    return scores


def _paired(a, b):
    result = {}
    for key, values in a.items():
        diff = values.astype(float) - b[key]
        gain, se = float(diff.mean()), float(diff.std(ddof=1)/np.sqrt(len(diff)))
        result[key] = dict(gain=gain, se=se, supported=gain > 2*se, adverse=gain < -2*se)
    return result


def _decision(primary):
    held, clean = primary['diagonal'], primary['clean']
    gain = held['gain'] > 2*held['se']
    near = clean['gain']-2*clean['se'] > -.02
    return dict(diagonal_gain=gain, near_clean=near, passed=gain and near)


def run(stage, seed, ex):
    n, m = SIZES[stage]
    full = stage == 'full'
    raw = idx._staged() if full else idx._fixture(seed, (n, m))
    x = idx._idx(raw['train-images-idx3-ubyte.gz'], n, True)
    y = idx._idx(raw['train-labels-idx1-ubyte.gz'], n, False)
    # Learn one layout from unmodified training examples before any test data is decoded.
    layout_seed = BASE_SEED if full else seed
    groups = lag_digits._groups(stage, layout_seed, x, y, ex.select)['learned']
    query = idx._idx(raw['t10k-images-idx3-ubyte.gz'], m, True)
    answers = {k: _forecast(ex, k, groups, x, y, query) for k in METHODS}
    digests = {k: {v: sha256(a.tobytes()).hexdigest() for v, a in pred.items()}
               for k, pred in answers.items()}
    if full:
        _check(ex.records['baseline']['model']['sha256'] == BASE_MODEL and
               all(digests['baseline'][k] == v for k, v in BASE_PRED.items()), '073 replay')
    truth = idx._idx(raw['t10k-labels-idx1-ubyte.gz'], m, False)
    methods, scores = {}, {}
    for k, predictions in answers.items():
        hits = {v: a == truth for v, a in predictions.items()}
        scores[k] = _metrics(hits)
        methods[k] = dict(
            accuracy={v: float(a.mean()) for v, a in scores[k].items()},
            prediction_sha256=digests[k],
            correct_bits_le_base64={v: b64encode(np.packbits(a, bitorder='little')).decode('ascii')
                                    for v, a in hits.items()})
    paired = {k: _paired(scores['augmented'], scores[k]) for k in ('baseline', 'repeated')}
    return dict(train=n, test=m, dataset='MNIST' if full else 'synthetic IDX fixture',
                layout_seed=layout_seed, tables=len(groups),
                train_views=list(AXIAL), held_out_views=list(DIAGONAL),
                idx_sha256={k[:-3]: sha256(v).hexdigest() for k, v in raw.items()},
                methods=methods, paired=paired,
                decision=_decision(paired['baseline']) if full else None)


def verify(stage, seed, result, models, selection):
    """Rebuild image-level paired statistics from saved masks, with no test data."""
    r = result
    n, m = SIZES[stage]
    full = stage == 'full'
    layout_seed = BASE_SEED if full else seed
    groups = lag_digits.PASSES[stage]*16
    _check((r['train'], r['test']) == (n, m) and r['layout_seed'] == layout_seed
           and r['dataset'] == ('MNIST' if full else 'synthetic IDX fixture')
           and r['train_views'] == list(AXIAL) and r['held_out_views'] == list(DIAGONAL)
           and r['tables'] == len(selection) == groups, 'digit split')
    _check(r['methods'].keys() == models.keys() == METHODS.keys() and
           r['paired'].keys() == {'baseline', 'repeated'}, 'digit controls')
    rng = np.random.default_rng([layout_seed, 7301])
    used = set()
    for i, row in enumerate(selection):
        if i % 16 == 0:
            pools = rng.permutation(784).reshape(16, 49)
        chosen = row['selected']
        _check(row['seed'] == layout_seed+i+1 and row['rows'] == n and row['candidates'] == 49
               and len(chosen) == len(set(chosen)) == 14
               and all(type(j) is int and 0 <= j < 49 for j in chosen), 'digit selection')
        used.update(pools[i % 16, chosen].tolist())
    if full:
        _check(models['baseline']['model']['sha256'] == BASE_MODEL and
               all(r['methods']['baseline']['prediction_sha256'][k] == v for k, v in BASE_PRED.items()),
               '073 replay')
    scores = {}
    for k, factor in METHODS.items():
        model, rec = models[k], r['methods'][k]
        _check(model['train'] == factor*n and model['input_columns'] == sorted(used)
               and model['target_bytes'] == list(range(10)) and model['input_width'] == 784
               and model['model']['tables'] == groups and model['model']['alphabet'] == 2
               and model['score_rows'] == m*9 and model['vote_entries'] == m*90, 'digit model')
        masks = rec['correct_bits_le_base64']
        _check(masks.keys() == VIEWS.keys() == rec['prediction_sha256'].keys(), 'digit views')
        counts = {}
        for v in VIEWS:
            data = b64decode(masks[v], validate=True)
            seq = np.unpackbits(np.frombuffer(data, np.uint8), bitorder='little')
            _check(len(seq) == (m+7)//8*8 and not seq[m:].any(), 'digit hit mask')
            counts[v] = seq[:m].astype(np.int64)
        counts['all_nine'] = (sum(counts.values()) == 9).astype(np.int64)
        counts['axial'] = sum(counts[v] for v in AXIAL if v != 'clean')
        counts['diagonal'] = sum(counts[v] for v in DIAGONAL)
        scores[k] = counts
        _check(rec['accuracy'].keys() == counts.keys(), 'accuracy fields')
        for v, values in counts.items():
            width = 4 if v in ('axial', 'diagonal') else 1
            _close(rec['accuracy'][v], int(values.sum())/(width*m))
        if full and k == 'baseline':
            _check(counts['clean'].sum() == 9198 and counts['right'].sum() == 8778, '073 counts')
    for control, comparison in r['paired'].items():
        _check(comparison.keys() == scores['augmented'].keys(), 'comparison fields')
        for v, row in comparison.items():
            d = scores['augmented'][v] - scores[control][v]
            width = 4 if v in ('axial', 'diagonal') else 1
            total, squares = int(d.sum()), int((d*d).sum())
            gain = total/(m*width)
            se = sqrt((m*squares-total**2)/(m*m*(m-1)))/width
            _close(row['gain'], gain)
            _close(row['se'], se)
            _check(row['supported'] == (gain > 2*se) and row['adverse'] == (gain < -2*se),
                   'paired direction')
    pairs = r['paired']['baseline']
    wins = pairs['diagonal']['supported']
    clean = pairs['clean']['gain'] - 2*pairs['clean']['se'] > -.02
    expected = dict(diagonal_gain=wins, near_clean=clean, passed=wins and clean)
    _check(r['decision'] == (expected if full else None), 'digit decision')
