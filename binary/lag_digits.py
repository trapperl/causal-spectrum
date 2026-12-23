"""073. Predict a digit byte after its 784 binary raster bytes."""
from base64 import b64encode
from hashlib import sha256

import numpy as np

import shared_digits as idx


SIZES = dict(idx.SIZES, smoke=(8192, 1000), pilot=(12000, 1600))
PASSES = {'smoke': 1, 'pilot': 2, 'full': 8}
POOL, WIDTH = 49, 14
HAND_SEED = 16900000
# results/070-mnist/summary.json, result.methods.joint.prediction_sha256.
HAND_DIGEST = 'e4b0ed9c6d54866182b6914f1a2f43daf3e8a58bcd70c5dd4940dbc62aceb82b'


def _digest(array):
    return sha256(array.tobytes(order='C')).hexdigest()


def _groups(stage, seed, x, y, select):
    """Partition all positions equally, changing the pools on each pass."""
    pools = np.random.default_rng([seed, 7301])
    control = np.random.default_rng([seed, 7302])
    learned, random = [], []
    for _ in range(PASSES[stage]):
        for pool in pools.permutation(784).reshape(-1, POOL):
            selected = select(x[:, pool], y, WIDTH, seed+1+len(learned))
            if (len(set(selected)) != WIDTH or len(selected) != WIDTH
                    or min(selected) < 0 or max(selected) >= POOL):
                raise ValueError('Expected distinct positions in the candidate pool')
            learned.append(tuple(int(pool[i]) for i in selected))
            random.append(tuple(control.choice(pool, WIDTH, replace=False).tolist()))
    return dict(learned=learned, random=random, hand=idx._groups(HAND_SEED))


def _shift(query):
    """Shift each test image right one pixel with zero padding and no wrapping."""
    images = query.reshape(-1, 28, 28)
    shifted = np.zeros_like(images)
    shifted[:, :, 1:] = images[:, :, :-1]
    return shifted.reshape(-1, 784)


def _freeze(model, query):
    """Order by clean winner minus runner-up, breaking ties by lower test index."""
    n = len(query)
    votes = model.scores(query)
    if votes.dtype != np.int64 or votes.shape != (n, 256) or votes.min() <= 0:
        raise ValueError('Expected positive integer votes for all 256 byte values')
    clean = votes.argmax(1).astype(np.uint8)
    top = np.partition(votes, -2, axis=1)[:, -2:]
    margin = top[:, 1]-top[:, 0]
    order = np.argsort(-margin, kind='stable')
    shifted = model.scores(_shift(query))
    if shifted.dtype != np.int64 or shifted.shape != (n, 256) or shifted.min() <= 0:
        raise ValueError('Bad shifted byte votes')
    return dict(clean=clean, shifted=shifted.argmax(1).astype(np.uint8),
                votes=votes, order=order, margin=margin)


def _stats(data, truth):
    votes, clean, shifted = data['votes'], data['clean'], data['shifted']
    n = len(truth)
    hits, stress = clean == truth, shifted == truth
    bits = np.log2(votes.sum(1)/votes[np.arange(n), truth])
    coverage = {}
    for percent in (90, 99, 100):
        kept = n*percent//100
        good = int(hits[data['order'][:kept]].sum())
        coverage[str(percent)] = dict(kept=kept, correct=good, risk=(kept-good)/kept)
    mask = b64encode(np.packbits(~hits, bitorder='little').tobytes()).decode('ascii')
    return dict(error_bits_le_base64=mask, correct=int(hits.sum()), accuracy=float(hits.mean()),
                bits_per_byte=float(bits.mean()), prediction_sha256=_digest(clean),
                shifted_correct=int(stress.sum()), shifted_accuracy=float(stress.mean()),
                shifted_prediction_sha256=_digest(shifted),
                order_sha256=_digest(data['order'].astype('<u4')), coverage=coverage)


def _pairs(answers, field, truth):
    out = {}
    hits = (answers['learned'][field] == truth).astype(np.int8)
    for key in ('random', 'hand'):
        d = hits - (answers[key][field] == truth)
        out[key] = dict(learned_only=int((d == 1).sum()), control_only=int((d == -1).sum()),
                        gain=float(d.mean()), se=float(d.std(ddof=1)/np.sqrt(len(truth))))
    return out


def _decision(accuracy, pairs):
    other, hand = pairs['random'], pairs['hand']
    gates = dict(at_least_90=accuracy >= .90, beats_random=other['gain'] > 2*other['se'],
                 near_hand=hand['gain']-2*hand['se'] > -.03)
    return dict(**gates, passed=all(gates.values()))


def _review(answers, truth):
    """Diagnostic disagreements only. Every test label still counts in the main score."""
    data = answers['learned']
    wrong = data['clean'] != truth
    index = data['order']
    return [dict(index=int(i), predicted=int(data['clean'][i]), official=int(truth[i]),
                 hand=int(answers['hand']['clean'][i]), margin=int(data['margin'][i]))
            for i in index[wrong[index]][:20]]


def run(stage, seed, fit, select):
    n, m = SIZES[stage]
    scored = stage == 'full'
    raw = idx._staged() if scored else idx._fixture(seed, (n, m))
    x = idx._idx(raw['train-images-idx3-ubyte.gz'], n, True)
    y = idx._idx(raw['train-labels-idx1-ubyte.gz'], n, False)
    groups = _groups(stage, seed, x, y, select)
    query = idx._idx(raw['t10k-images-idx3-ubyte.gz'], m, True)
    answers = {}
    for name, tables in groups.items():
        model = fit(name, x, y, tables, 2)
        answers[name] = _freeze(model, query)
        del model
    if scored and _digest(answers['hand']['clean']) != HAND_DIGEST:
        raise ValueError('Clean hand predictions disagree with published 070')
    # Decode test labels only after clean and stress predictions and rankings are fixed.
    truth = idx._idx(raw['t10k-labels-idx1-ubyte.gz'], m, False)
    methods = {k: _stats(v, truth) for k, v in answers.items()}
    pairs = _pairs(answers, 'clean', truth)
    return dict(dataset='MNIST' if scored else 'synthetic IDX fixture', train=n, test=m,
                idx_sha256={k[:-3]: sha256(v).hexdigest() for k, v in raw.items()},
                pixel_threshold_inclusive=128, passes=PASSES[stage], pool=POOL,
                selected_width=WIDTH, learned_columns=[list(g) for g in groups['learned']],
                hand_seed=HAND_SEED, methods=methods, paired_vs_learned=pairs,
                shifted_pairs=_pairs(answers, 'shifted', truth),
                high_margin_disagreements=_review(answers, truth),
                decision=_decision(methods['learned']['accuracy'], pairs) if scored else None)
