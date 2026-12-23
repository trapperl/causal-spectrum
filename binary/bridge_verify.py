"""Replay selected experiment 011 blocks on CPU from the reviewed checkout.

Use --sample after fetching a published report. Use --indices to reproduce
another reviewer's selection. Check the adjacent model.json, sum every score
column and recompute only the selected blocks. Include index 0 to retrain
the exported Walsh model and check its weights directly. Integer results must
match exactly. Each JEPA score may differ by at most one percentage point.
"""
import argparse
import json
from pathlib import Path
import re
from secrets import SystemRandom

from bridge_experiment import COLUMNS, CORE_COLUMNS, block, fingerprint


# Explicit replay limits independent of the result under review.
PROFILES = dict(overnight=(16, 64, 320, 1_300_000), pilot=(2, 4, 4, 1299500))
STRIDE = 100


def denominators(record):
    """Recover denominators in the same order as the integer score vector."""
    counts, sizes = [], []
    for column in COLUMNS:
        group, arm = column.split('/')
        part = 'core' if column in CORE_COLUMNS else 'neural'
        row = record[part]['totals'][group][arm]
        value, n = row['correct'], row['n']
        if type(n) is not int or n <= 0 or type(value) is not int or not 0 <= value <= n:
            raise ValueError(f'Invalid count for {column}')
        counts.append(value)
        sizes.append(n)
    if counts != record['scores']:
        raise ValueError('Recorded scores disagree with counts')
    return sizes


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
    count, machines, steps, base = PROFILES[cfg['profile']]
    expected = dict(study='011', blocks=count, machines=machines, steps=steps,
                    base=base, stride=STRIDE)
    for k, v in expected.items():
        if type(cfg.get(k)) is not type(v) or cfg[k] != v:
            raise ValueError(f'Invalid 011 setting {k}')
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
    sizes = summary.get('block_denominators')
    if (not isinstance(scores, list) or len(scores) != count or
            not all(isinstance(row, list) and len(row) == len(COLUMNS)
                    and all(type(x) is int and x >= 0 for x in row) for row in scores)):
        raise ValueError('Invalid block scores')
    if (not isinstance(sizes, list) or len(sizes) != count or
            not all(isinstance(row, list) and len(row) == len(COLUMNS)
                    and all(type(n) is int and n > 0 for n in row) for row in sizes)):
        raise ValueError('Invalid block denominators')
    for column, values, ns in zip(COLUMNS, zip(*scores), zip(*sizes)):
        group, method = column.split('/')
        try:
            cell = summary['totals'][group][method]
            total, n = cell['correct'], cell['n']
        except (KeyError, TypeError) as exc:
            raise ValueError(f'Missing total for {column}') from exc
        if (type(total) is not int or total != sum(values) or type(n) is not int
                or n != sum(ns) or any(x > limit for x, limit in zip(values, ns))):
            raise ValueError(f'Block sum disagrees with total for {column}')
    return count, machines, steps, base


def verify(summary, indices=None, sample=None, model=None):
    count, machines, steps, base = _validate(summary)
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
        record, _ = block(seed, machines, steps)
        if (record['base'] != seed or record['per_condition'] != machines
                or record['steps'] != steps
                or fingerprint(record['core']) != summary['block_digests'][i]):
            raise ValueError(f'Block {i} core digest mismatch')
        ns = denominators(record)
        if ns != summary['block_denominators'][i]:
            raise ValueError(f'Block {i} denominator mismatch')
        if i == 0 and fingerprint(record['model']) != summary['model_digest']:
            raise ValueError('CPU-trained model differs from exported model')
        failures = []
        for name, expected, actual, n in zip(COLUMNS, summary['block_scores'][i],
                                              record['scores'], ns):
            delta = actual - expected
            if name in CORE_COLUMNS:
                if delta:
                    raise ValueError(f'Block {i} core score mismatch for {name}')
                continue
            print(f'Block {i} {name} CPU {actual}/{n}, published {expected}/{n}, '
                  f'difference {100*delta/n:+.6f} pp', flush=True)
            if 100 * abs(delta) > n:
                failures.append(name)
        if failures:
            raise ValueError(f'Block {i} JEPA difference exceeds 1 pp for {", ".join(failures)}')
        print('Matched core and passed JEPA tolerance for block', i, 'base', seed, flush=True)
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
