"""085. Paired, uncorrected CPU generation diagnostics at two prefix depths."""
from hashlib import sha256
from itertools import groupby
import re
from time import perf_counter_ns

import numpy as np

import next_memory
from shared_audit import _check


STREAM = 85004
LENGTH = {'smoke': 64, 'pilot': 128, 'full': 1024}
DEPTHS = (6, 12)
# Each original paragraph supplies exactly its last 256 bytes. No training or test
# passage is used as a prompt. Only the generated continuation is measured.
PROMPTS = tuple(p[-256:] for p in (
    b'Our first trial used an empty tray with a narrow ledge near the bottom. '
    b'In the second trial we added a row of stones and opened two gates. '
    b'Each gate released the same number of grains, but one opened a little later. '
    b'After a hundred steps, we counted the grains in each corner and found that ',
    b'The old hill station had a clock with a small brass lever on its side. '
    b'Every evening the keeper moved the lever and wrote a number in a red book. '
    b'One foggy morning a visitor came up the path and asked to see the previous '
    b'week of readings. As she turned the last page she noticed that ',
    b'We want to predict the next observation from a series of short messages. '
    b'Each message contains a question and one word from an earlier answer. '
    b'The reader can keep only a small part of the history. To find out how '
    b'often it chooses the right word, we set up a comparison between ',
))


def select(histories, rules):
    """Compute the fixed reader decision once per context at all model sizes."""
    _check(histories.ndim==2 and histories.shape[1]==256 and
           histories.dtype==np.uint8 and len(histories)>0, 'reader histories')
    original, larger = rules
    keys = next_memory._patterns(histories)
    rate = np.minimum(original[keys].max(axis=1) >> 10, 65536)
    weight = np.maximum(0, rate-16384)*4//3
    copied = histories[np.arange(len(histories)), larger[keys].argmax(axis=1)]
    return copied, weight


def boost(copied, weight, scores):
    _check(scores.shape==(len(copied),256) and len(copied)==len(weight) and
           scores.dtype==np.int64 and scores.min()>=1 and
           scores.max()<=(2**63-1)//(256*65536),'reader votes')
    out = scores.copy()
    out[np.arange(len(copied)),copied] += scores.sum(axis=1)*weight//65536
    return out


def apply_reader(histories, rules, scores):
    """083 read4. The larger reader picks the byte, the original sets the bonus."""
    return boost(*select(histories, rules), scores)


def _draws(seed, i, length):
    rng = np.random.default_rng([seed, STREAM, i])
    return rng.bit_generator.random_raw(length)


def _generate(model, depth, rules, prompt, draws):
    """One row per step. Use the same 64-bit quantile at both depths."""
    history = np.frombuffer(prompt, dtype=np.uint8)[::-1].copy()
    data = bytearray()
    start = perf_counter_ns()
    for draw in draws:
        votes = model.predict_depth(history[None,:12], depth)
        cdf = apply_reader(history[None,:], rules, votes)[0].cumsum()
        threshold = (int(draw)*int(cdf[-1])) >> 64
        value = int(np.searchsorted(cdf, threshold, side='right'))
        data.append(value)
        history[1:] = history[:-1]
        history[0] = value
    return bytes(data), perf_counter_ns()-start


def _measure(raw, docs):
    try:
        raw.decode('utf-8')
        valid = True
    except UnicodeDecodeError:
        valid = False
    distinct = len({raw[i:i+32] for i in range(len(raw)-31)})
    # Fixed stride on the output only. Every training offset is eligible, but
    # matches never bridge documents. Do not store generated or training text.
    blocks = [raw[i:i+32] for i in range(0, len(raw), 32)]
    found = {b for b in set(blocks) if any(b in doc for doc in docs)}
    return dict(sha256=sha256(raw).hexdigest(), valid_utf8=valid,
                printable=sum(32 <= b <= 126 or b in (9,10,13) for b in raw),
                distinct=len(set(raw)),
                longest_run=max(sum(1 for _ in g) for _,g in groupby(raw)),
                repeated32=len(raw)-31-distinct,
                copied32=sum(b in found for b in blocks))


def _settings(seed, length):
    prompts = [sha256(p).hexdigest() for p in PROMPTS]
    draws = [sha256(_draws(seed,i,length).astype('<u8').tobytes()).hexdigest()
             for i in range(len(PROMPTS))]
    return dict(length=length, stream=STREAM, prompts=prompts, draws=draws)


def run(stage, seed, model, rules, docs):
    length = LENGTH[stage]
    methods = {}
    for depth in DEPTHS:
        samples, elapsed = [], 0
        for i,prompt in enumerate(PROMPTS):
            raw, ns = _generate(model, depth, rules, prompt, _draws(seed,i,length))
            elapsed += ns
            samples.append(_measure(raw, docs))
        methods[str(depth)] = dict(elapsed_ns=elapsed, samples=samples)
    return dict(**_settings(seed,length), train_files=len(docs),
                train_bytes=sum(map(len,docs)), methods=methods)


def fingerprint(result):
    return dict(result, methods={k:v['samples'] for k,v in result['methods'].items()})


def verify(stage, seed, result):
    """Check settings and count bounds. Recomputing byte metrics needs generation."""
    length = LENGTH[stage]
    _check(all(result[k] == v for k,v in _settings(seed,length).items()) and
           result['methods'].keys() == set(map(str,DEPTHS)) and
           result['train_bytes'] >= result['train_files'] > 0, 'sample settings')
    for row in result['methods'].values():
        _check(type(row['elapsed_ns']) is int and row['elapsed_ns'] > 0 and
               len(row['samples']) == len(PROMPTS), 'sample count and time')
        for s in row['samples']:
            _check(re.fullmatch('[a-f0-9]{64}',s['sha256']) and type(s['valid_utf8']) is bool and
                   all(type(s[k]) is int for k in ('printable','distinct','longest_run',
                                                   'repeated32','copied32')) and
                   0 <= s['printable'] <= length and 1 <= s['distinct'] <= min(256,length) and
                   1 <= s['longest_run'] <= length-s['distinct']+1 and
                   0 <= s['repeated32'] <= length-32 and 0 <= s['copied32'] <= length//32,
                   'sample metrics')
