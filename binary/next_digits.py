"""080. Share a local pattern table across four locations within each region."""
from base64 import b64decode, b64encode
from hashlib import sha256
from math import sqrt

import numpy as np

import lag_digits
import scale_digits as previous
import shared_digits as idx
from shared_audit import _check, _close


SIZES = dict(lag_digits.SIZES)
DOUBLE = {'up': (-2, 0), 'down': (2, 0), 'left': (0, -2), 'right': (0, 2)}
# A one-pixel shift changes the sampled lattice. Keep it separate from the
# two-pixel shifts, which move between the locations of a shared table.
SINGLE = {name+'_one': (dy//2, dx//2) for name, (dy, dx) in DOUBLE.items()}
SHIFTS = {**DOUBLE, **SINGLE}
SHEARS = {'lean_left': 1, 'lean_right': -1}
VIEWS = ('clean', *SHIFTS, *SHEARS)
POOLS = {'shift': tuple(DOUBLE), 'one_pixel': tuple(SINGLE), 'shear': tuple(SHEARS)}
METHODS = {'shared': 4, 'untied': 4, 'baseline': 1}
PHASES = ((0, 0), (0, 1), (1, 0), (1, 1))
GRID = np.arange(144).reshape(12, 12)
GROUPS = [tuple(GRID[y:y+4, x:x+4].ravel().tolist()) + (144, 145)
          for y in range(0, 9, 2) for x in range(0, 9, 2)]


def _view(x, name):
    """Apply only the test transformation. All displacements use zero padding."""
    if name == 'clean':
        return x
    if name in SHIFTS:
        return previous._shift(x, *SHIFTS[name])
    # Displace row r by round((r-13.5)/4.5) pixels or its negative.
    rows = np.arange(28)
    delta = SHEARS[name]*((2*rows-27+4)//9)
    src = np.arange(28)[None, :]-delta[:, None]
    dst = x.reshape(-1, 28, 28)[:, rows[:, None], src.clip(0, 27)]
    dst[:, (src < 0) | (src >= 28)] = 0
    return dst.reshape(-1, 784)


def _patch_rows(images, tied):
    """Four sampling grids per original raster. Keep the source image order."""
    src = images.reshape(-1, 28, 28)
    out = np.empty((4, len(src), 146), dtype=np.uint8)
    for i, (dy, dx) in enumerate(PHASES):
        y, x = 1 + 2*dy, 1 + 2*dx
        out[i, :, :144] = src[:, y:y+24:2, x:x+24:2].reshape(-1, 144)
        # Untied assigns a separate key space to each location. Shared always
        # uses zero. Both have exactly the same group widths and vote weights.
        out[i, :, 144:] = (0, 0) if tied else (dy, dx)
    return out.reshape(-1, 146)


def _patch_answers(model, images, tied):
    raw = model.scores(_patch_rows(images, tied))
    _check(raw.shape == (4*len(images), 256) and raw.dtype == np.int64, 'patch votes')
    # CPU and CUDA score each row independently before this fixed integer sum.
    total = raw.reshape(4, len(images), 256).sum(axis=0)
    return total.argmax(axis=1).astype(np.uint8)


def _forecast(ex, name, x, y, query, reference):
    if name == 'baseline':
        model = ex.fit(name, x, y, reference, 2)
        return {k: model.predict(_view(query, k)) for k in VIEWS}
    tied = name == 'shared'
    model = ex.fit(name, _patch_rows(x, tied), np.tile(y, 4), GROUPS, 2)
    return {k: _patch_answers(model, _view(query, k), tied) for k in VIEWS}


def _metrics(hits):
    metrics = dict(hits)
    for name, parts in POOLS.items():
        metrics[name] = np.mean([hits[k] for k in parts], axis=0)
    metrics['all_eleven'] = np.logical_and.reduce(list(hits.values()))
    return metrics


def _decision(stats, shared_bytes, untied_bytes):
    shift, clean = stats['shift'], stats['clean']
    gain = shift['gain'] > 2*shift['se']
    near = clean['gain'] - 2*clean['se'] > -.03
    smaller = shared_bytes < untied_bytes
    return dict(shift_gain=gain, near_clean=near, smaller=smaller,
                passed=gain and near and smaller)


def run(stage, seed, ex):
    n, m = SIZES[stage]
    full = stage == 'full'
    raw = idx._staged() if full else idx._fixture(seed, (n, m))
    x = idx._idx(raw['train-images-idx3-ubyte.gz'], n, True)
    y = idx._idx(raw['train-labels-idx1-ubyte.gz'], n, False)
    layout_seed = previous.BASE_SEED if full else seed
    reference = lag_digits._groups(stage, layout_seed, x, y, ex.select)['learned']
    query = idx._idx(raw['t10k-images-idx3-ubyte.gz'], m, True)
    answers = {k: _forecast(ex, k, x, y, query, reference) for k in METHODS}
    digests = {k: {v: sha256(a.tobytes()).hexdigest() for v, a in pred.items()}
               for k, pred in answers.items()}
    if full:
        _check(ex.records['baseline']['model']['sha256'] == previous.BASE_MODEL and
               digests['baseline']['clean'] == previous.BASE_PRED['clean'] and
               digests['baseline']['right_one'] == previous.BASE_PRED['right'], '073 replay')
    # All methods and transformed answers are fixed before decoding test labels.
    truth = idx._idx(raw['t10k-labels-idx1-ubyte.gz'], m, False)
    methods, scores = {}, {}
    for k, pred in answers.items():
        hits = {v: a == truth for v, a in pred.items()}
        scores[k] = _metrics(hits)
        methods[k] = dict(
            accuracy={v: float(a.mean()) for v, a in scores[k].items()},
            prediction_sha256=digests[k],
            correct_bits_le_base64={v: b64encode(np.packbits(a, bitorder='little')).decode('ascii')
                                    for v, a in hits.items()})
    paired = {k: previous._paired(scores['shared'], scores[k]) for k in ('untied', 'baseline')}
    sizes = [ex.records[k]['stored_bytes'] for k in ('shared', 'untied')]
    return dict(train=n, test=m, dataset='MNIST' if full else 'synthetic IDX fixture',
                layout_seed=layout_seed, views=list(VIEWS), regions=len(GROUPS),
                phases=[list(p) for p in PHASES], methods=methods, paired=paired,
                idx_sha256={k[:-3]: sha256(v).hexdigest() for k, v in raw.items()},
                decision=_decision(paired['untied'], *sizes) if full else None)


def verify(stage, seed, result, models, selection):
    """Rebuild image-level gains from individual masks and verify storage accounting."""
    r = result
    n, m = SIZES[stage]
    full = stage == 'full'
    layout_seed = previous.BASE_SEED if full else seed
    groups = lag_digits.PASSES[stage]*16
    _check((r['train'], r['test']) == (n, m) and r['layout_seed'] == layout_seed
           and r['dataset'] == ('MNIST' if full else 'synthetic IDX fixture')
           and r['regions'] == 25 and r['phases'] == [list(p) for p in PHASES]
           and r['views'] == list(VIEWS) and len(selection) == groups, 'vision split')
    _check(r['methods'].keys() == models.keys() == METHODS.keys() and
           r['paired'].keys() == {'baseline', 'untied'}, 'vision controls')
    rng = np.random.default_rng([layout_seed, 7301])
    used = set()
    for i, row in enumerate(selection):
        if i % 16 == 0:
            pools = rng.permutation(784).reshape(16, 49)
        chosen = row['selected']
        _check(row['seed'] == layout_seed+i+1 and row['rows'] == n and row['candidates'] == 49
               and len(chosen) == len(set(chosen)) == 14
               and all(type(j) is int and 0 <= j < 49 for j in chosen), 'reference selection')
        used.update(pools[i % 16, chosen].tolist())
    if full:
        _check(models['baseline']['model']['sha256'] == previous.BASE_MODEL and
               r['methods']['baseline']['prediction_sha256']['clean'] ==
               previous.BASE_PRED['clean'] and
               r['methods']['baseline']['prediction_sha256']['right_one'] ==
               previous.BASE_PRED['right'], '073 reference')
    scores = {}
    for k, factor in METHODS.items():
        model, rec = models[k], r['methods'][k]
        layout = model['model']
        baseline = k == 'baseline'
        columns = sorted(used) if baseline else list(range(146))
        tables, width = (groups, 14) if baseline else (25, 18)
        # Dense layout from shared_tables.Model.describe, plus the column and target maps.
        size = 16 + 8*10 + tables*(8+2*width) + layout['rows']*(8+4*10)
        _check(model['train'] == factor*n and model['input_columns'] == columns
               and model['target_bytes'] == list(range(10))
               and model['input_width'] == (784 if baseline else 146)
               and layout['columns'] == len(columns) and layout['classes'] == 10
               and layout['tables'] == tables and layout['alphabet'] == 2
               and layout['parameter_bytes'] == size
               and model['stored_bytes'] == size + 2*len(columns) + 10
               and model['score_rows'] == factor*m*11 and model['vote_entries'] == factor*m*110,
               'vision layout')
        masks = rec['correct_bits_le_base64']
        _check(masks.keys() == set(VIEWS) == rec['prediction_sha256'].keys(), 'views')
        counts = {}
        for v in VIEWS:
            data = b64decode(masks[v], validate=True)
            seq = np.unpackbits(np.frombuffer(data, np.uint8), bitorder='little')
            _check(len(seq) == (m+7)//8*8 and not seq[m:].any(), 'hit mask')
            counts[v] = seq[:m].astype(np.int64)
        counts['all_eleven'] = (sum(counts.values()) == 11).astype(np.int64)
        for name, parts in POOLS.items():
            counts[name] = sum(counts[v] for v in parts)
        scores[k] = counts
        _check(rec['accuracy'].keys() == counts.keys(), 'accuracy fields')
        for v, values in counts.items():
            _close(rec['accuracy'][v], int(values.sum())/(m*len(POOLS.get(v, (v,)))))
        if full and baseline:
            _check(counts['clean'].sum() == 9198 and counts['right_one'].sum() == 8778,
                   '073 counts')
    for control, comparison in r['paired'].items():
        _check(comparison.keys() == scores['shared'].keys(), 'comparison fields')
        for v, row in comparison.items():
            d = scores['shared'][v] - scores[control][v]
            width = len(POOLS.get(v, (v,)))
            total, squares = int(d.sum()), int((d*d).sum())
            gain = total/(m*width)
            se = sqrt((m*squares-total**2)/(m*m*(m-1)))/width
            _close(row['gain'], gain)
            _close(row['se'], se)
            _check(row['supported'] == (gain > 2*se) and row['adverse'] == (gain < -2*se),
                   'paired direction')
    pair = r['paired']['untied']
    wins = pair['shift']['supported']
    clean = pair['clean']['gain'] - 2*pair['clean']['se'] > -.03
    smaller = models['shared']['stored_bytes'] < models['untied']['stored_bytes']
    expected = dict(shift_gain=wins, near_clean=clean, smaller=smaller,
                    passed=wins and clean and smaller)
    _check(r['decision'] == (expected if full else None), 'vision decision')
