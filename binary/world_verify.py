"""Replay selected experiment 010 blocks on CPU from the reviewed checkout.

Use --sample after fetching a published report. Use --indices to reproduce
another reviewer's selection. Check the adjacent model.json, sum every score
column and recompute only the selected blocks. Include index 0 to retrain
the exported model and check its weights directly.
"""
import argparse
import json
from pathlib import Path
import re
from secrets import SystemRandom

from world_experiment import COLUMNS, block, fingerprint


# Explicit replay limits independent of the result under review.
PROFILES = dict(overnight=(64, 128, 1_200_000), pilot=(2, 8, 1199500))
STRIDE = 100


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('Duplicate JSON field')
    return obj


def _read(path):
    with path.open('rb') as stream:
        data = stream.read(1 << 20)
    if len(data) >= 1 << 20:
        raise ValueError('Published file must be smaller than 1 MiB')
    return json.loads(data, object_pairs_hook=_unique)


def _validate(summary):
    if not isinstance(summary, dict) or summary.get('status') != 'complete':
        raise ValueError('Expected a completed run')
    identity = summary.get('identity')
    cfg = identity.get('settings') if isinstance(identity, dict) else None
    if not isinstance(cfg, dict) or cfg.get('profile') not in ('pilot', 'overnight'):
        raise ValueError('Missing or invalid profile')
    count, machines, base = PROFILES[cfg['profile']]
    expected = dict(study='010', blocks=count, machines=machines, base=base, stride=STRIDE)
    for k, v in expected.items():
        if type(cfg.get(k)) is not type(v) or cfg[k] != v:
            raise ValueError(f'Invalid 010 setting {k}')
    if type(summary.get('completed')) is not int or summary['completed'] != count:
        raise ValueError('Incomplete block count')
    digests = summary.get('block_digests')
    if (not isinstance(digests, list) or len(digests) != count or
            not all(isinstance(h, str) and re.fullmatch('[0-9a-f]{64}', h) for h in digests)):
        raise ValueError('Invalid block digests')
    if fingerprint(digests) != summary.get('digest'):
        raise ValueError('Overall digest mismatch')
    model_digest = summary.get('model_digest')
    if not isinstance(model_digest, str) or not re.fullmatch('[0-9a-f]{64}', model_digest):
        raise ValueError('Missing or invalid trained model digest')
    if summary.get('score_columns') != list(COLUMNS):
        raise ValueError('Unexpected score columns or order')
    scores = summary.get('block_scores')
    if (not isinstance(scores, list) or len(scores) != count or
            not all(isinstance(row, list) and len(row) == len(COLUMNS)
                    and all(type(x) is int and x >= 0 for x in row) for row in scores)):
        raise ValueError('Invalid block scores')
    for column, values in zip(COLUMNS, zip(*scores)):
        group, method, metric = column.split('/')
        try:
            total = summary['totals'][group][method][metric]
        except (KeyError, TypeError) as exc:
            raise ValueError(f'Missing total for {column}') from exc
        if type(total) is not int or total != sum(values):
            raise ValueError(f'Block sum disagrees with total for {column}')
    return count, machines, base


def verify(summary, indices=None, sample=None, model=None):
    count, machines, base = _validate(summary)
    if model is not None and (not isinstance(model, dict) or not model
                              or fingerprint(model) != summary['model_digest']):
        raise ValueError('Published model digest mismatch')
    if (indices is None) == (sample is None):
        raise ValueError('Choose either explicit indices or a random sample')
    if sample is not None:
        if type(sample) is not int or not 1 <= sample <= count:
            raise ValueError('Sample must be between 1 and the block count')
        indices = SystemRandom().sample(range(count), sample)
    if (not indices or not all(type(i) is int and 0 <= i < count for i in indices)
            or len(set(indices)) != len(indices)):
        raise ValueError('Expected distinct, in-range zero-based block indices')
    print('Replaying', summary['identity']['settings']['profile'], 'blocks', *indices, flush=True)
    for i in indices:
        seed = base + STRIDE*i
        record, _ = block(seed, machines)
        if record['base'] != seed or fingerprint(record) != summary['block_digests'][i]:
            raise ValueError(f'Block {i} digest mismatch')
        if record['scores'] != summary['block_scores'][i]:
            raise ValueError(f'Block {i} score mismatch')
        if i == 0 and fingerprint(record['model']) != summary['model_digest']:
            raise ValueError('CPU-trained model differs from exported model')
        print('Matched CPU digest and scores for block', i, 'base', seed, flush=True)
    return indices


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--summary', required=True, type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--indices', type=int, nargs='+', help='Zero-based block indices')
    group.add_argument('--sample', type=int, help='Number of distinct blocks to draw now')
    args = p.parse_args()
    try:
        model = _read(args.summary.with_name('model.json'))
        if not isinstance(model, dict) or not model:
            raise ValueError('Expected a nonempty model object')
        verify(_read(args.summary), args.indices, args.sample, model)
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == '__main__':
    main()
