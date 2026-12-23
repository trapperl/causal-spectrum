"""074. Discover predictive offsets in raw document bytes. No cross-file histories."""
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from shared_letters import HOLDOUT


ROOT = Path(__file__).resolve().parent
WIDTH = 256
DEPTH = 6
HAND = tuple(range(DEPTH))
MARGIN = 0.10


def _split(stage):
    """Use the same files as 071. Keep punctuation, spaces and all UTF-8 bytes."""
    path = ROOT/'shared_text.json'
    if path.is_symlink():
        raise ValueError('Linked manifest')
    raw = path.read_bytes()
    manifest = json.loads(raw)
    if (len(manifest) != 81 or not set(HOLDOUT) <= manifest.keys()
            or not all(re.fullmatch(r'[A-Z0-9-]+[.]md', f) for f in manifest)):
        raise ValueError('Invalid document manifest')
    pool = sorted(set(manifest)-set(HOLDOUT))
    if stage == 'smoke':
        train, test = pool[:4], pool[4:6]
    elif stage == 'pilot':
        train, test = pool[:12], pool[12:16]
    elif stage == 'full':
        train, test = pool, list(HOLDOUT)
    else:
        raise ValueError('Unknown profile')
    return manifest, dict(manifest_sha256=sha256(raw).hexdigest(), train_files=train,
                          test_files=test)


def _read(manifest, names):
    result = {}
    for name in names:
        path = ROOT/name
        if path.is_symlink():
            raise ValueError('Linked document')
        data = path.read_bytes()
        if len(data) <= WIDTH or sha256(data).hexdigest() != manifest[name]:
            raise ValueError('Unexpected document length or digest for '+name)
        result[name] = data
    return result


def _examples(docs):
    """Column zero is lag one. Each target starts after a full history in this file."""
    windows = [np.lib.stride_tricks.sliding_window_view(np.frombuffer(d, np.uint8), WIDTH+1)
               for d in docs]
    x = np.concatenate([w[:, -2::-1] for w in windows])
    y = np.concatenate([w[:, -1] for w in windows])
    return x, y


def _key(x, indices):
    k = np.zeros(len(x), dtype=np.int64)
    for i in indices:
        k = (k << 8) + x[:, i]
    return k


def _trigram(x, y, query):
    """Add one to every next-byte count, including unseen byte pairs."""
    seen, row = np.unique(_key(x, (0, 1)), return_inverse=True)
    counts = np.bincount(row*256+y, minlength=(len(seen)+1)*256).reshape(-1, 256)+1
    lookup = np.full(65536, len(seen), dtype=np.int64)
    lookup[seen] = np.arange(len(seen))
    return counts[lookup[_key(query, (0, 1))]]


def _measure(scores, truth, novel, docs):
    if scores.shape != (len(truth), 256) or scores.dtype != np.int64 or scores.min() < 1:
        raise ValueError('Expected 256 positive integer scores per byte')
    guesses = scores.argmax(1).astype(np.uint8)
    correct = guesses == truth
    # Floating-point conversion is confined to the evaluator.
    bits = np.log2(scores.sum(1) / scores[np.arange(len(truth)), truth])

    def stats(index):
        return dict(n=len(correct[index]), correct=int(correct[index].sum()),
                    accuracy=float(correct[index].mean()), bits_per_byte=float(bits[index].mean()))

    by_doc = {}
    begin = 0
    for name, data in docs.items():
        end = begin+len(data)-WIDTH
        by_doc[name] = stats(slice(begin, end))
        begin = end
    return dict(prediction_sha256=sha256(guesses.tobytes()).hexdigest(),
                pooled=stats(slice(None)), documents=by_doc,
                novel=stats(novel) if novel.any() else None)


def _sample(model, seed, n):
    """Generate bytes after the scored predictions. No document or test labels needed."""
    rng = np.random.default_rng([seed, 74002])
    prompt = (b'The first step of the experiment is to predict the next observation.\n'
              * WIDTH)[-WIDTH:]
    context = np.frombuffer(prompt, np.uint8)[::-1].copy()
    sample = bytearray()
    for _ in range(n):
        cumulative = model.scores(context[None])[0].cumsum(dtype=np.int64)
        token = int(np.searchsorted(cumulative, rng.integers(cumulative[-1]), side='right'))
        sample.append(token)
        context[1:] = context[:-1]
        context[0] = token
    try:
        sample.decode('utf-8')
        valid = True
    except UnicodeDecodeError:
        valid = False
    return dict(length=n, prompt_sha256=sha256(prompt).hexdigest(), sha256=sha256(sample).hexdigest(),
                ascii_bytes=sum(v < 128 for v in sample), valid_utf8=valid)


def _compare(methods, names, scored):
    def values(k):
        return np.array([methods[k]['documents'][f]['bits_per_byte'] for f in names])

    def paired(d):
        return dict(gain=float(d.mean()), se=float(d.std(ddof=1)/np.sqrt(len(d))),
                    n=len(d), better=int((d > 0).sum()), worse=int((d < 0).sum()))

    pairs, families = {}, {}
    for key in ('random', 'trigram', 'hand'):
        delta = values(key)-values('learned')
        pairs[key] = paired(delta)
        if scored:
            # The test filenames are paired by research family in the original split.
            families[key] = paired(delta.reshape(-1, 2).mean(1))
    decision = None
    if scored:
        wins = {k: pairs[k]['gain'] > 2*pairs[k]['se'] for k in ('random', 'trigram')}
        close = pairs['hand']['gain'] - 2*pairs['hand']['se'] > -MARGIN
        decision = dict(beats_controls=wins, close_to_hand=close, passed=close and all(wins.values()))
    return dict(paired=pairs, family_sensitivity=families, decision=decision)


def run(stage, seed, fit, select):
    manifest, meta = _split(stage)
    train = _read(manifest, meta['train_files'])
    x, y = _examples(train.values())
    # Finish offset selection before opening any evaluation document.
    learned = tuple(map(int, select(x, y, DEPTH, seed)))
    if (len(learned) != DEPTH or len(set(learned)) != DEPTH
            or min(learned) < 0 or max(learned) >= WIDTH):
        raise ValueError('Invalid learned offsets')
    first = int(np.random.default_rng([seed, 74001]).integers(1, WIDTH-DEPTH+1))
    offsets = dict(learned=learned, hand=HAND, random=tuple(range(first, first+DEPTH)))
    test = _read(manifest, meta['test_files'])
    query, truth = _examples(test.values())
    # Score all methods on the same novel subset, using only eligible training inputs.
    novel = ~np.isin(_key(query, learned), _key(x, learned), kind='sort')
    methods = {}
    for name, columns in offsets.items():
        groups = [columns[:j] for j in range(1, DEPTH+1)]
        model = fit(name, x, y, groups, 256)
        methods[name] = _measure(model.scores(query), truth, novel, test)
        if name == 'learned':
            generation = _sample(model, seed, 96 if stage == 'full' else 8)
        del model
    methods['trigram'] = _measure(_trigram(x, y, query), truth, novel, test)
    return dict(dataset='Raw Causal Spectrum Markdown bytes', train=len(y), test=len(truth),
                width=WIDTH, teacher_forcing=True, novel_count=int(novel.sum()),
                lags={name: [i+1 for i in cols] for name, cols in offsets.items()},
                same_as_hand=learned == HAND, truth_sha256=sha256(truth.tobytes()).hexdigest(),
                methods=methods, generation=generation,
                **meta, **_compare(methods, meta['test_files'], stage == 'full'))
