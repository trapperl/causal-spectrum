"""077. Exact sparse replication of 074 and a nested next-byte learning curve."""
from hashlib import sha1, sha256
import json
from pathlib import Path
import re

import numpy as np

import lag_text
import scale_sparse
import shared_run as base
from shared_audit import _check, _close, _pair

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / 'scale_corpus.json'
EXTRA = ROOT.parent / 'research' / 'bqp-cancellation-geometry'
# Ascending, nested training sizes. The rule, 074 positions and evaluation bytes stay fixed.
LEVELS = {'p06': 16, 'p12': 8, 'p25': 4, 'p50': 2, 'p100': 1}
SOURCES = ('original', 'added')
ORDER = tuple(range(6))
GROUPS = [ORDER[:i+1] for i in ORDER]
MODEL074 = '64c4d6d58ddd35084ce8f6e34a2e2537da796344ecd74081519d93ba77a7187c'
PRED074 = '48ef78c3f20df46b927aca29fe3638ca3a2fa089f57c133cf90956d1b01ed683'


def _plan(stage):
    original, split = lag_text._split('full')
    pool = split['train_files']
    if stage != 'full':
        n, m = {'smoke': (12, 2), 'pilot': (24, 4)}[stage]
        return original, {}, [(pool[:n], pool[n:n+m]),
                              (pool[n+m:2*n+m], pool[2*n+m:2*(n+m)])]
    _check(not MANIFEST.is_symlink(), 'linked manifest')
    meta = json.loads(MANIFEST.read_bytes())
    extra, test = meta['files'], meta['holdout']
    _check(len(extra) == len({h for _, h in extra.values()}) == 233 and
           len(set(test)) == len(test) == 10 and set(test) < set(extra) and
           all(re.fullmatch(r'(?:[a-z_]+/)?[A-Za-z0-9_-]+[.]md', p) and
               512 < n < 250000 and re.fullmatch('[0-9a-f]{40}', h)
               for p, (n, h) in extra.items()), 'additional text manifest')
    return original, extra, [(pool, split['test_files']), (sorted(set(extra)-set(test)), test)]


def _extra(files, names):
    out = {}
    for name in names:
        path = EXTRA/name
        _check(not any(p.is_symlink() for p in (EXTRA.parent, EXTRA, path.parent, path))
               and path.is_file() and path.stat().st_size == files[name][0], 'corpus file')
        data = path.read_bytes()
        # Match Git's immutable blob identifier before using the file as raw bytes.
        obj = b'blob '+str(len(data)).encode()+b'\0'+data
        _check(sha1(obj).hexdigest() == files[name][1], 'corpus blob')
        out[name] = data
    return out


def _examples(docs):
    """Materialize only the six positions chosen in 074, after a full 256-byte history."""
    windows = [np.lib.stride_tricks.sliding_window_view(np.frombuffer(data, np.uint8), 7)
               [lag_text.WIDTH-6:] for data in docs.values()]
    x = np.concatenate([w[:, 5::-1] for w in windows])
    y = np.concatenate([w[:, 6] for w in windows])
    return x, y


def _data(stage):
    original, extra, plan = _plan(stage)
    seen = set()
    def read(index, names):
        docs = (_extra(extra, names) if index and extra else lag_text._read(original, names))
        for data in docs.values():
            key = sha256(data).digest()
            _check(key not in seen, 'duplicate document')
            seen.add(key)
        return docs
    training = [read(i, train) for i, (train, _) in enumerate(plan)]
    tests = {name: read(i, plan[i][1]) for i, name in enumerate(SOURCES)}
    x, y = map(np.concatenate, zip(*[_examples(docs) for docs in training]))
    old = sum(len(d)-lag_text.WIDTH for d in training[0].values())
    return x, y, old, tests, base.digest(plan)


def _sparse(ex, name, x, y):
    devices = {}
    rec = dict(train=len(y), score_rows=0, vote_entries=0, fit_ns={}, predict_ns={})
    for device in ex.backend.devices:
        model, ns = base.timed(device, scale_sparse.fit, x, y, device=device)
        info = model.describe()
        _check(not devices or info == rec['model'], 'sparse trained tables')
        rec['model'] = info
        rec['stored_bytes'] = info['parameter_bytes'] + 2*len(ORDER)
        rec['fit_ns'][device], rec['predict_ns'][device] = ns, 0
        devices[device] = model
        base.host_peak()
    ex.records[name] = rec
    return base.Checked(devices, rec)


def _pairwise(first, last, tests):
    out = {}
    by_source = []
    for source in SOURCES:
        def losses(row):
            return np.array([row[source]['documents'][p]['bits_per_byte'] for p in tests[source]])
        by_source.append(losses(first)-losses(last))
    for key, d in zip((*SOURCES, 'all'), by_source+[np.concatenate(by_source)], strict=True):
        out[key] = dict(gain=float(d.mean()), se=float(d.std(ddof=1)/np.sqrt(len(d))),
                        n=len(d), better=int((d>0).sum()), worse=int((d<0).sum()))
    return out


def _decision(dense, compact, pair):
    smaller = 10*compact <= dense
    improves = pair['gain'] > 2*pair['se']
    return dict(tenfold_smaller=smaller, scales=improves, passed=smaller and improves)


def _ambiguity(x, y):
    """Best deterministic six-byte guess on these training rows, using their own counts."""
    pairs, counts = np.unique((lag_text._key(x, ORDER) << 8)+y, return_counts=True)
    contexts = pairs >> 8
    first = np.r_[0, np.flatnonzero(contexts[1:] != contexts[:-1])+1]
    ambiguous = np.diff(np.r_[first, len(pairs)]) > 1
    hits = int(np.maximum.reduceat(counts, first).sum())
    return dict(contexts=len(first), multiple_targets=int(ambiguous.sum()),
                ambiguous_rows=int(np.add.reduceat(counts, first)[ambiguous].sum()),
                modal_hits=hits, training_ceiling=hits/len(y))


def run(stage, seed, ex):
    x, y, old, tests, split = _data(stage)
    rng = np.random.default_rng([seed, 7701])
    order = rng.permutation(len(y))
    # Test histories absent even from the largest fit give one fixed subset at every size.
    present = np.unique(lag_text._key(x, ORDER))
    evals = {}
    for name, docs in tests.items():
        q, truth = _examples(docs)
        novel = ~np.isin(lag_text._key(q, ORDER), present, kind='sort')
        evals[name] = q, truth, novel
    del present
    methods = {}
    dense = ex.fit('dense', x[:old], y[:old], GROUPS, 256)
    anchor = _sparse(ex, 'compact', x[:old], y[:old])
    methods['compact'] = {}
    for name, (q, truth, novel) in evals.items():
        scores = anchor.scores(q)
        _check(np.array_equal(scores, dense.scores(q)), 'dense to sparse score equivalence')
        methods['compact'][name] = lag_text._measure(scores, truth, novel, tests[name])
        del scores
    del dense, anchor
    if stage == 'full':
        _check(ex.records['dense']['model']['sha256'] == MODEL074 and
               methods['compact']['original']['prediction_sha256'] == PRED074, '074 replay')
    for key, divisor in LEVELS.items():
        ids = order[:len(order)//divisor]
        model = _sparse(ex, key, x[ids], y[ids])
        methods[key] = {}
        for name, (q, truth, novel) in evals.items():
            scores = model.scores(q)
            methods[key][name] = lag_text._measure(scores, truth, novel, tests[name])
            del scores
        del model
    pairs = {key: _pairwise(methods[key], methods['p100'], tests)
             for key in ('compact', 'p06', 'p12', 'p25', 'p50')}
    a, b = [ex.records[k]['stored_bytes'] for k in ('dense', 'compact')]
    ambiguity = dict(compact=_ambiguity(x[:old], y[:old]), p100=_ambiguity(x, y))
    return dict(train=len(x), test=sum(len(v[0]) for v in evals.values()), original_train=old,
                plan_sha256=split, order_sha256=sha256(order.astype('<u4').tobytes()).hexdigest(),
                lags=[i+1 for i in ORDER], compression_ratio=a/b,
                documents={k: list(docs) for k, docs in tests.items()},
                test_counts={k: len(v[0]) for k, v in evals.items()},
                novel_counts={k: int(v[2].sum()) for k, v in evals.items()},
                methods=methods, paired_vs_largest=pairs, ambiguity=ambiguity,
                decision=_decision(a, b, pairs['p06']['all']) if stage == 'full' else None)


def verify(stage, seed, result, models, selection):
    r = result
    n, m = r['train'], r['test']
    _, _, plan = _plan(stage)
    names = {k: p[1] for k, p in zip(SOURCES, plan, strict=True)}
    _check(not selection and r['lags'] == list(range(1, 7)) and
           r['plan_sha256'] == base.digest(plan) and r['documents'] == names and
           m == sum(r['test_counts'].values()) and 0 < r['original_train'] < n < 4000000 and
           r['methods'].keys() == {'compact', *LEVELS} and
           models.keys() == {'dense', 'compact', *LEVELS}, 'text split')
    order = np.random.default_rng([seed, 7701]).permutation(n)
    _check(r['order_sha256'] == sha256(order.astype('<u4').tobytes()).hexdigest(), 'row order')
    a, b = models['dense'], models['compact']
    _check(a['byte_votes_sha256'] == b['votes_sha256'] and
           a['score_rows'] == m and a['vote_entries'] == m*len(a['target_bytes']) and
           a['input_columns'] == list(ORDER) and a['train'] == r['original_train'] and
           a['stored_bytes'] == a['model']['parameter_bytes'] + 12 + len(a['target_bytes']) and
           a['model']['rows'] == b['model']['rows'], 'anchor equivalence')
    _close(r['compression_ratio'], a['stored_bytes']/b['stored_bytes'])
    for k, size in [('compact', r['original_train']), ('p100', n)]:
        stats = r['ambiguity'][k]
        _check(0 <= stats['multiple_targets'] <= stats['contexts'] <= stats['modal_hits'] <= size
               and stats['multiple_targets']*2 <= stats['ambiguous_rows'] <= size
               and stats['multiple_targets'] <= size-stats['modal_hits'] <= stats['ambiguous_rows'],
               'training context ambiguity')
        _close(stats['training_ceiling'], stats['modal_hits']/size)
    if stage == 'full':
        old = r['methods']['compact']['original']
        _check((n, m, r['original_train'], r['test_counts']['original']) ==
               (3567005, 163853, 610190, 82366) and a['stored_bytes'] == 149988917
               and a['model']['sha256'] == MODEL074 and old['prediction_sha256'] == PRED074
               and old['pooled']['correct'] == 51307 and b['stored_bytes'] == 5325634
               and r['ambiguity']['compact']['modal_hits'] == 466727, '074 reference')
        _close(old['pooled']['bits_per_byte'], 1.9708328540558782)
    for key, method in r['methods'].items():
        rec = models[key]
        layout = rec['model']
        expected = r['original_train'] if key == 'compact' else n//LEVELS[key]
        _check(rec['train'] == expected and rec['score_rows'] == m and
               rec['vote_entries'] == m*256 and layout['tables'] == 6 and
               layout['parameter_bytes'] == 2112+10*layout['entries'] and
               layout['rows'] <= layout['entries'] <= 6*expected and
               rec['stored_bytes'] == layout['parameter_bytes']+12 and
               method.keys() == names.keys(), 'sparse model')
        for source, paths in names.items():
            row = method[source]
            docs = [row['documents'][p] for p in paths]
            pooled, unseen = row['pooled'], row['novel']
            count = r['novel_counts'][source]
            _check(row['documents'].keys() == set(paths) and
                   sum(d['n'] for d in docs) == pooled['n'] == r['test_counts'][source] and
                   sum(d['correct'] for d in docs) == pooled['correct'] and
                   0 <= count <= pooled['n'] and
                   (unseen['n'] == count if count else unseen is None), 'text counts')
            for d in docs+[pooled]+([unseen] if unseen else []):
                _check(0 <= d['correct'] <= d['n'] and 0 <= d['bits_per_byte'] < 64, 'byte score')
                _close(d['accuracy'], d['correct']/d['n'])
            _close(pooled['bits_per_byte'], sum(d['bits_per_byte']*d['n'] for d in docs)/pooled['n'])
    pairs = r['paired_vs_largest']
    _check(pairs.keys() == set(r['methods'])-{'p100'}, 'scaling controls')
    for key, rec in pairs.items():
        all_diffs = []
        for source, paths in names.items():
            def losses(k):
                return [r['methods'][k][source]['documents'][p]['bits_per_byte'] for p in paths]
            diffs = np.subtract(losses(key), losses('p100'))
            _pair(rec[source], diffs)
            all_diffs.extend(diffs)
        supported = _pair(rec['all'], all_diffs)
        if key == 'p06':
            improves = supported
    small = b['stored_bytes']*10 <= a['stored_bytes']
    gates = dict(tenfold_smaller=small, scales=improves, passed=small and improves)
    _check(r['decision'] == (gates if stage == 'full' else None), 'scaling decision')
