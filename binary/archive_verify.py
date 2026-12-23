"""Replay selected experiment 026 blocks on CPU from the reviewed checkout.

Use --all to replay the full run, --sample to draw a subset or --indices to
reproduce another reviewer's selection. Check the adjacent model.json and
smoke.json where available, sum every score column, verify all paired
statistics and recompute the selected blocks. Include index 0 to retrain
the exported model and check integer values exactly, floats within 1e-5.
The planning fixture must match exactly. Each score may differ by up to
one percentage point across CPU environments.
"""
import argparse
import json
import math
from pathlib import Path
import re
from secrets import SystemRandom

from diagnose_verify import _check_rate
from glide_verify import model_difference, _read
from inquiry_run import PHASES, timing_summary as _timing_summary
from night_run import estimate
from scientist_verify import MODEL_LIMIT
from world_run import timing_sample
from archive_experiment import block, columns, comparisons, contrasts, fingerprint


# Explicit replay limits independent of the result under review.
STUDIES = ('026',)
REFERENCE = Path(__file__).with_name('archive-results')/'cpu.json'
PROFILES = dict(overnight=(16, 256, 0), pilot=(2, 32, -500))
STRIDE = 100


def matches(record, study, base, machines):
    expected = dict(base=base, per_condition=machines,
                    comparisons=comparisons(study) * machines)
    return (record.get('study') == study
            and all(type(record.get(k)) is int and record[k] == v for k, v in expected.items()))


def denominators(record):
    """Recover denominators in the same order as the integer score vector."""
    counts, sizes = [], []
    for column in columns(record['study']):
        group, arm = column.split('/')
        row = record['totals'][group][arm]
        value, n = row['correct'], row['n']
        if type(n) is not int or n <= 0 or type(value) is not int or not 0 <= value <= n:
            raise ValueError(f'Invalid count for {column}')
        counts.append(value)
        sizes.append(n)
    if counts != record['scores'] or any(type(x) is not int for x in record['scores']):
        raise ValueError('Recorded scores disagree with counts')
    return sizes


def _check_paired(study, paired, scores, sizes):
    """Recalculate matched block wins, ties, gains and standard errors."""
    n = len(scores)
    expected = {}
    names = columns(study)
    for group, pairs in contrasts(study).items():
        for left, right in pairs:
            a, b = (names.index(f'{group}/{m}') for m in (left, right))
            if sizes[a] != sizes[b]:
                raise ValueError('Unequal denominators in a matched contrast')
            expected[f'{group}/{left}-{right}'] = (a, b)
    if not isinstance(paired, dict) or paired.keys() != expected.keys():
        raise ValueError('Missing or unexpected paired comparisons')
    for key, (a, b) in expected.items():
        deltas = [(row[a]-row[b])/sizes[a] for row in scores]
        mu = math.fsum(deltas)/n
        se = math.sqrt(math.fsum((x-mu)**2 for x in deltas)/(n*(n-1)))
        row = paired[key]
        counts = dict(wins=sum(x > 0 for x in deltas), ties=deltas.count(0.), blocks=n)
        if not isinstance(row, dict) or any(type(row.get(k)) is not int or row[k] != v
                                            for k, v in counts.items()):
            raise ValueError(f'Invalid paired counts for {key}')
        _check_rate(row.get('gain'), mu)
        _check_rate(row.get('se'), se)


def timing_summary(samples, machines, elapsed):
    """Throughput counts the training stream and includes the cost of evaluation."""
    timing = _timing_summary(samples, machines, elapsed)
    timing['evaluation_worlds'] = len(samples)*machines
    return timing


def _check_timing(summary, count, machines):
    """Rebuild throughput and fit costs from each measured training sequence."""
    timing = summary.get('timing')
    elapsed = summary.get('elapsed_seconds')
    if (not isinstance(timing, dict) or type(elapsed) not in (float, int)
            or not 0 < elapsed <= summary['identity']['settings']['limit_seconds']):
        raise ValueError('Invalid run timing')
    rows = [timing.get('block_'+k) for k in ('phase_seconds', 'wall_seconds', 'cpu_seconds')]
    if any(not isinstance(row, list) or len(row) != count for row in rows):
        raise ValueError('Missing block timing samples')
    samples = []
    for phases, wall, cpu in zip(*rows):
        if (not isinstance(phases, dict) or phases.keys() != PHASES
                or any(type(t) not in (int, float) for t in (wall, cpu, *phases.values()))):
            raise ValueError('Invalid block timing sample')
        samples.append(timing_sample(phases, wall, cpu))
    if timing_summary(samples, machines, elapsed) != timing:
        raise ValueError('Inconsistent timing totals or throughput')


def _validate(summary):
    if not isinstance(summary, dict) or summary.get('status') != 'complete':
        raise ValueError('Expected a completed run')
    identity = summary.get('identity')
    cfg = identity.get('settings') if isinstance(identity, dict) else None
    if not isinstance(cfg, dict) or cfg.get('profile') not in ('pilot', 'overnight'):
        raise ValueError('Missing or invalid profile')
    study = cfg.get('study')
    if study not in STUDIES:
        raise ValueError('Expected experiment 026')
    count, machines, offset = PROFILES[cfg['profile']]
    main = 2_800_000
    base = main + offset
    expected = dict(blocks=count, machines=machines, training_device='cpu',
                    smoke_base=2799800, smoke_machines=16, limit_seconds=5400,
                    checkpoint_timeout_seconds=1500, cuda_allocator_bytes=2**31,
                    timing_base=main - (600 if offset else 100),
                    device='cpu' if cfg['profile'] == 'pilot' else 'cuda',
                    base=base, stride=STRIDE)
    for k, v in expected.items():
        if type(cfg.get(k)) is not type(v) or cfg[k] != v:
            raise ValueError(f'Invalid {study} setting {k}')
    if summary.get('smoke') != json.loads(REFERENCE.read_text())['digest']:
        raise ValueError('Invalid smoke fixture')
    if type(summary.get('completed')) is not int or summary['completed'] != count:
        raise ValueError('Incomplete block count')
    _check_timing(summary, count, machines)
    digests = summary.get('block_digests')
    if (not isinstance(digests, list) or len(digests) != count or
            not all(isinstance(h, str) and re.fullmatch('[0-9a-f]{64}', h) for h in digests)):
        raise ValueError('Invalid block digests')
    if fingerprint(digests) != summary.get('digest'):
        raise ValueError('Overall digest mismatch')
    model_digest = summary.get('model_digest')
    if not isinstance(model_digest, str) or not re.fullmatch('[0-9a-f]{64}', model_digest):
        raise ValueError('Missing or invalid trained model digest')
    names = columns(study)
    if summary.get('score_columns') != list(names):
        raise ValueError('Unexpected score columns or order')
    scores = summary.get('block_scores')
    sizes = summary.get('block_denominators')
    if (not isinstance(scores, list) or len(scores) != count or
            not all(isinstance(row, list) and len(row) == len(names)
                    and all(type(x) is int and x >= 0 for x in row) for row in scores)):
        raise ValueError('Invalid block scores')
    if (not isinstance(sizes, list) or len(sizes) != count or
            not all(isinstance(row, list) and len(row) == len(names)
                    and all(type(n) is int and n > 0 for n in row) for row in sizes)):
        raise ValueError('Invalid block denominators')
    if any(row != sizes[0] for row in sizes):
        raise ValueError('Denominators changed between blocks')
    schema = {}
    for name in names:
        group, arm = name.split('/')
        schema.setdefault(group, set()).add(arm)
    for key in ('totals', 'rates'):
        cells = summary.get(key)
        if (not isinstance(cells, dict) or cells.keys() != schema.keys()
                or any(not isinstance(cells[g], dict) or cells[g].keys() != arms
                       for g, arms in schema.items())):
            raise ValueError(f'Unexpected {key} schema')
    for column, values, ns in zip(names, zip(*scores), zip(*sizes)):
        group, method = column.split('/')
        try:
            cell = summary['totals'][group][method]
            total, n = cell['correct'], cell['n']
            rate = summary['rates'][group][method]
        except (KeyError, TypeError) as exc:
            raise ValueError(f'Missing total for {column}') from exc
        if (type(total) is not int or total != sum(values) or type(n) is not int
                or n != sum(ns) or any(x > limit for x, limit in zip(values, ns))):
            raise ValueError(f'Block sum disagrees with total for {column}')
        _check_rate(rate, total/n)
    _check_paired(study, summary.get('paired'), scores, sizes[0])
    return count, machines, base


def check_clearance(identity, smoke):
    """Match the published clearance to the same experiment and device."""
    cfg = identity['settings']
    count = cfg['smoke_machines'] * comparisons(cfg['study'])
    expected = json.loads(REFERENCE.read_text())
    if (not isinstance(smoke, dict) or smoke.get('identity') != identity
            or smoke.get('status') != 'ready' or smoke.get('smoke_digest') != expected['digest']
            or count <= 0 or count != expected['comparisons'][cfg['study']]
            or type(smoke.get('parity_comparisons')) is not int
            or type(smoke.get('cuda_cpu_comparisons')) is not int
            or smoke.get('parity_comparisons') != count
            or smoke.get('cuda_cpu_comparisons') != (count if cfg['device'] == 'cuda' else 0)):
        raise ValueError('Different environment, missing clearance or invalid parity count')
    seconds = smoke.get('timing_seconds')
    if (type(seconds) not in (int, float)
            or not math.isfinite(seconds) or seconds <= 0
            or smoke.get('estimated_full_seconds') != estimate(seconds, cfg['blocks'])
            or smoke.get('machines_per_second') != round(cfg['machines']/seconds, 3)
            or not isinstance(smoke.get('phase_seconds'), dict)
            or smoke['phase_seconds'].keys() != PHASES
            or any(type(x) not in (float, int) or not math.isfinite(x) or x < 0
                   for x in smoke['phase_seconds'].values())):
        raise ValueError('Invalid smoke timing or estimate')


def check_smoke(summary, smoke):
    check_clearance(summary['identity'], smoke)
    if smoke['estimated_full_seconds'] != summary.get('estimate_seconds'):
        raise ValueError('Summary estimate differs from smoke')


def verify(summary, indices=None, sample=None, model=None):
    count, machines, base = _validate(summary)
    study = summary['identity']['settings']['study']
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
    profile = summary['identity']['settings']['profile']
    print('Replaying', study, profile, 'blocks', *indices, flush=True)
    for i in indices:
        seed = base + STRIDE*i
        record, _ = block(study, seed, machines)
        if (not matches(record, study, seed, machines)
                or fingerprint(record['core']) != summary['block_digests'][i]):
            raise ValueError(f'Block {i} core digest mismatch')
        ns = denominators(record)
        if ns != summary['block_denominators'][i]:
            raise ValueError(f'Block {i} denominator mismatch')
        if i == 0:
            if model is not None:
                error = model_difference(model, record['model'])
                print(f'Block 0 model maximum absolute float difference {error:.9g}', flush=True)
            elif fingerprint(record['model']) != summary['model_digest']:
                raise ValueError('Provide the exported model to compare floating-point weights')
        failures = []
        for name, expected, actual, n in zip(
                columns(study), summary['block_scores'][i], record['scores'], ns):
            delta = actual - expected
            print(f'Block {i} {name} CPU {actual}/{n}, published {expected}/{n}, '
                  f'difference {100*delta/n:+.6f} pp', flush=True)
            if 100 * abs(delta) > n:
                failures.append(name)
        if failures:
            raise ValueError(f'Block {i} difference exceeds 1 pp for {", ".join(failures)}')
        print('Matched fixture and passed score tolerance for block', i, 'base', seed, flush=True)
    return indices


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--summary', required=True, type=Path)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--indices', type=int, nargs='+', help='Zero-based block indices')
    group.add_argument('--sample', type=int, help='Number of distinct blocks to draw now')
    group.add_argument('--all', action='store_true', help='Replay every block in the report')
    args = p.parse_args()
    try:
        path = args.summary.with_name('model.json')
        if path.stat().st_size > MODEL_LIMIT:
            raise ValueError('Trained model exceeds its 128 KiB public size limit')
        model = _read(path)
        if not isinstance(model, dict) or not model:
            raise ValueError('Expected a nonempty model object')
        summary = _read(args.summary)
        count, _, _ = _validate(summary)
        smoke = args.summary.with_name('smoke.json')
        if smoke.exists():
            check_smoke(summary, _read(smoke))
        indices = list(range(count)) if args.all else args.indices
        verify(summary, indices, args.sample, model)
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == '__main__':
    main()
