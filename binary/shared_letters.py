"""071. Predict normalized characters in held-out Causal Spectrum documents."""
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np


ROOT = Path(__file__).resolve().parent
ALPHABET = b' abcdefghijklmnopqrstuvwxyz'
K, WIDTH = len(ALPHABET), 8
HOLDOUT = tuple(family+suffix for family in ('DIRECT', 'TRAVEL', 'ROLLOUT', 'RULES', 'HORIZON')
                for suffix in ('.md', '-RESULTS.md'))
JOINT = [tuple(range(i, WIDTH)) for i in reversed(range(WIDTH))]
SINGLE = [(i,) for i in range(WIDTH)]


def _normalize(raw):
    """Only ASCII letters and a single space between runs. Include Markdown source."""
    return re.sub(rb'[^a-z]+', b' ', raw.lower()).strip()


def _load(stage):
    path = ROOT/'shared_text.json'
    manifest = path.read_bytes()
    expected = json.loads(manifest)
    if (path.is_symlink() or len(expected) != 81 or not set(HOLDOUT) <= expected.keys()
            or not all(re.fullmatch(r'[A-Z0-9-]+[.]md', f) for f in expected)):
        raise ValueError('Invalid document manifest')
    train = sorted(set(expected)-set(HOLDOUT))
    if stage == 'smoke':
        fit_files, test_files = train[:4], train[4:6]
    elif stage == 'pilot':
        fit_files, test_files = train[:12], train[12:16]
    elif stage == 'full':
        fit_files, test_files = train, HOLDOUT
    else:
        raise ValueError('Unknown stage')

    def read(name):
        source = ROOT/name
        if source.is_symlink():
            raise ValueError('Linked document')
        data = source.read_bytes()
        if sha256(data).hexdigest() != expected[name]:
            raise ValueError('Unexpected document digest for '+name)
        return _normalize(data)

    return ([read(f) for f in fit_files], {f: read(f) for f in test_files},
            dict(manifest_sha256=sha256(manifest).hexdigest(), train_files=fit_files,
                 test_files=list(test_files)))


def _ids(text):
    # Space = 0, a-z = 1-26.
    return np.searchsorted(np.frombuffer(ALPHABET, dtype=np.uint8),
                           np.frombuffer(text, dtype=np.uint8)).astype(np.uint8)


def _examples(docs):
    """Teacher forcing. No window crosses a file boundary or contains its own target."""
    rows = np.concatenate([np.lib.stride_tricks.sliding_window_view(_ids(d), WIDTH+1)
                           for d in docs])
    return rows[:, :-1].copy(), rows[:, -1].copy()


def _controls(x, y, test):
    """Same scored rows as the shared model. Apply Laplace smoothing per class."""
    unigram = np.bincount(y, minlength=K)+1

    def history(a):
        return K*a[:, -2].astype(np.int64)+a[:, -1]

    counts = np.bincount(K*history(x)+y, minlength=K**3).reshape(K*K, K)+1
    return dict(unigram=np.broadcast_to(unigram, (len(test), K)), trigram=counts[history(test)])


def _overlap(train, test, width):
    """For each test target mark an exact context seen anywhere before a training target."""
    def windows(docs):
        return (d[i-width:i] for d in docs for i in range(width, len(d)))
    seen = set(windows(train))
    return np.fromiter((w in seen for w in windows(test)), dtype=bool)


def _sample(model, seed, train, n):
    """Free generation under the model's integer vote distribution, after test predictions."""
    rng = np.random.default_rng([seed, 7102])
    prompt = b'a bright'
    context = _ids(prompt)
    sample = bytearray()
    for _ in range(n):
        cdf = model.scores(context[None, :])[0].cumsum(dtype=np.int64)
        token = int(np.searchsorted(cdf, rng.integers(cdf[-1]), side='right'))
        sample.append(ALPHABET[token])
        context = np.append(context[1:], np.uint8(token))
    # Do not print long verbatim matches as novel generation.
    copied = any(sample[i:i+32] in d for i in range(n-31) for d in train)
    return dict(prompt=prompt.decode(), length=n, sha256=sha256(sample).hexdigest(),
                has_training_span_32=copied, continuation=None if copied else sample.decode())


def _measure(votes, truth, novel, test):
    if (votes.shape != (len(truth), K) or votes.dtype != np.int64 or votes.min() < 1):
        raise ValueError('Expected strictly positive integer scores')
    pred = votes.argmax(1)
    hit = pred == truth
    # Normalization and logs only here in the evaluator.
    bits = np.log2(votes.sum(1) / votes[np.arange(len(truth)), truth])

    def stats(index):
        return dict(n=len(hit[index]), correct=int(hit[index].sum()),
                    accuracy=float(hit[index].mean()), bits_per_char=float(bits[index].mean()))

    docs = {}
    start = 0
    for name, d in test.items():
        end = start+len(d)-WIDTH
        docs[name] = stats(slice(start, end))
        start = end
    return dict(prediction_sha256=sha256(pred.astype(np.uint8).tobytes()).hexdigest(),
                votes_sha256=sha256(votes.astype('<i8', copy=False).tobytes()).hexdigest(),
                pooled=stats(slice(None)), novel=stats(novel) if novel.any() else None,
                documents=docs)


def _compare(results, scored):
    def error(method):
        return np.array([row['bits_per_char'] for row in results[method]['documents'].values()])

    def pair(d):
        return dict(gain=float(d.mean()), se=float(d.std(ddof=1)/np.sqrt(len(d))),
                    better=int((d > 0).sum()), worse=int((d < 0).sum()), n=len(d))

    pairs, families = {}, {}
    for name in results:
        if name == 'joint':
            continue
        delta = error(name)-error('joint')
        pairs[name] = pair(delta)
        if scored:
            # HOLDOUT contains adjacent design and results documents for each family.
            families[name] = pair(delta.reshape(-1, 2).mean(1))
    decision = None
    if scored:
        beats = {m: v['gain'] > 2*v['se'] for m, v in pairs.items()}
        below = results['joint']['pooled']['bits_per_char'] < 3
        decision = dict(below_three=below, beats_controls=beats,
                        passed=bool(below and all(beats.values())))
    return dict(paired_vs_joint=pairs, family_sensitivity=families, decision=decision)


def run(stage, seed, fit):
    train, test, meta = _load(stage)
    x, y = _examples(train)
    query, truth = _examples(test.values())
    answers = _controls(x, y, query)
    shuffled = np.random.default_rng([seed, 7101]).permutation(y)
    # Hold out complete documents. No target is passed to scores and no table is updated.
    for name, labels, groups in [('single', y, SINGLE), ('shuffled', shuffled, JOINT),
                                 ('joint', y, JOINT)]:
        model = fit(name, x, labels, groups, K, K)
        answers[name] = model.scores(query)
        if name == 'joint':
            sample = _sample(model, seed, train, 96 if stage == 'full' else 8)
        del model

    seen = _overlap(train, test.values(), WIDTH)
    longer = _overlap(train, test.values(), 32)
    overlap = {'8': dict(matched=int(seen.sum()), eligible=len(seen)),
               '32': dict(matched=int(longer.sum()), eligible=len(longer))}
    results = {name: _measure(v, truth, ~seen, test) for name, v in answers.items()}
    return dict(dataset='Causal Spectrum Markdown', train=len(y), test=len(truth),
                alphabet=ALPHABET.decode(), context=WIDTH, teacher_forcing=True,
                truth_sha256=sha256(truth.tobytes()).hexdigest(), context_overlap=overlap,
                methods=results, generation=sample, **meta, **_compare(results, stage == 'full'))
