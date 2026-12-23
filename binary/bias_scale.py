"""Measure how often reusing fit observations lets a bad rule through.

Selection sees 24 bits. Each check panel swaps an increasing prefix of those
bits for observations on fresh words. A separate 24-word audit measures clean
prediction accuracy. A perfect audit does not establish rule equivalence.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from reuse_scale import (BANK, BATCH, CONFIGS, MAX_ERRORS, PARITY, PROBES,
                         data, responses, revision, winners)


SUITES = {'smoke': ([120], 256), 'batch': (list(range(121, 126)), 65536),
          'confirm': (list(range(126, 136)), 65536)}
FRESH = (0, 6, 12, 18, 24)
CONDITIONS = ('random', 'clean', 'noisy')
FLIP_RATE = .10
CUDA_CAP = 2**31


def inputs(seed, episodes):
    """Keep the previous fit and check draws. Append disjoint audit words."""
    words, labels = data(seed, episodes)
    rng = np.random.default_rng([88705, seed, 2])
    while len(words) < 3 * PROBES:
        word = tuple(rng.integers(3, size=int(rng.integers(5, 21))).tolist())
        if word not in words:
            words.append(word)
    return words, labels


def cases(seed, random_labels, recurrent, n_rules):
    """Sample pair candidates uniformly by row, including duplicate signatures."""
    # Skip two constants, single rules and their complements.
    rng = np.random.default_rng([88705, seed, 0])
    ids = rng.integers(2 + 2 * n_rules, len(recurrent), size=len(random_labels))
    targets = recurrent[ids]
    clean, audit = targets[:, :2 * PROBES], targets[:, 2 * PROBES:]
    noisy = clean ^ (np.random.default_rng([88705, seed, 1]).random(clean.shape) < FLIP_RATE)
    return dict(random=(random_labels, None), clean=(clean, audit), noisy=(noisy, audit))


def score(chosen, observed, audit):
    """Compute counts from frozen choices. The null has no clean target."""
    errors = chosen[:, :2 * PROBES] != observed
    fit, fresh = np.split(errors, 2, axis=1)
    stats = dict(episodes=len(chosen), fit_errors=int(fit.sum()),
                 fresh_errors=int(fresh.sum()), clean_disagreements=None,
                 good=None, bad=None, checks={})
    if audit is not None:
        disagreements = (chosen[:, 2 * PROBES:] != audit).sum(axis=1)
        good = disagreements == 0
        stats.update(clean_disagreements=int(disagreements.sum()),
                     good=int(good.sum()), bad=int((~good).sum()))
    for k in FRESH:
        # Unreplaced observations retain their original noise exactly.
        passed = fresh[:, :k].sum(axis=1) + fit[:, k:].sum(axis=1) <= MAX_ERRORS
        count = int(passed.sum())
        result = dict(passed=count, good_pass=None, bad_pass=None, false_accepts=count)
        if audit is not None:
            accepted_good = int((passed & good).sum())
            result.update(good_pass=accepted_good, bad_pass=count-accepted_good,
                          false_accepts=count-accepted_good)
        stats['checks'][str(k)] = result
    return stats


def evaluate(table, observed, audit, torch=None, smoke=False):
    """Choose from fit columns only. Check first-minimum tie breaking exactly."""
    fit, probes = table[:, :PROBES], observed[:, :PROBES]
    ids = np.concatenate(list(winners(fit, probes, torch)))
    for i, row in enumerate(probes[:PARITY]):
        if ids[i] != np.count_nonzero(fit != row, axis=1).argmin():
            raise AssertionError('Winner differs from integer Hamming search')
    compare = smoke and torch is not None
    if compare:
        cpu = np.concatenate(list(winners(fit, probes, None)))
        np.testing.assert_array_equal(ids, cpu)
    counts = score(table[ids], observed, audit)
    counts.update(integer_checks=min(len(ids), PARITY),
                  cpu_gpu_checks=len(ids) if compare else 0,
                  winner_sha256=sha256(ids.astype('<i8').tobytes()).hexdigest())
    return counts


def totals(rows):
    """Pool episode counts without averaging conditional rates across seeds."""
    def summed(records, key):
        if records[0][key] is None:
            return None
        return sum(record[key] for record in records)

    result = {k: summed(rows, k) for k in rows[0] if k not in ('checks', 'winner_sha256')}
    result['checks'] = {}
    for key in rows[0]['checks']:
        checks = [row['checks'][key] for row in rows]
        counts = {k: summed(checks, k) for k in checks[0]}
        counts['pass_rate'] = counts['passed'] / result['episodes']
        counts['false_accept_rate'] = counts['false_accepts'] / result['episodes']
        result['checks'][key] = counts
    return result


def cuda_backend(versions):
    try:
        import torch
    except ImportError:
        raise SystemExit('CUDA mode requires CUDA-enabled PyTorch.') from None
    if not torch.cuda.is_available():
        raise SystemExit('PyTorch cannot access CUDA.')
    capacity = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1., CUDA_CAP / capacity), 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    versions.update(torch=str(torch.__version__), cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(0))
    return torch


def run(out, device, suite):
    start = perf_counter()
    seeds, episodes = SUITES[suite]
    versions = dict(python=platform.python_version(), numpy=np.__version__)
    torch = cuda_backend(versions) if device == 'cuda' else None
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'summary.json'
    if path.exists():
        raise FileExistsError(f'{path} already exists. Use a fresh output directory.')
    bank = BANK.read_bytes()
    entries = json.loads(bank)['entries']
    rules = dict(recurrent=[e['rule'] for e in entries if len(e['worlds']) >= 2],
                 all=[e['rule'] for e in entries])
    settings = dict(suite=suite, device=device, seeds=seeds, episodes_per_seed=episodes,
                    conditions=CONDITIONS, batch=BATCH, fit_words=PROBES, check_words=PROBES,
                    audit_words=PROBES, fresh_counts=FRESH, max_errors=MAX_ERRORS,
                    noisy_flip_rate=FLIP_RATE, rule_counts={k:len(v) for k,v in rules.items()},
                    target_sampling='uniform recurrent pair row',
                    good='zero mistakes on 24 separate clean audit words',
                    false_accepts='all null passes or passes with at least one audit error',
                    null_fresh_probability=(PROBES+1)/2**PROBES,
                    cuda_allocator_cap_bytes=CUDA_CAP if torch else None, tf32=False)
    report = dict(commit=revision(), bank_sha256=sha256(bank).hexdigest(),
                  versions=versions, settings=settings, runs={}, seed_seconds={})
    for seed in seeds:
        begin = perf_counter()
        words, labels = inputs(seed, episodes)
        tables = {k:responses(rules[k], words) for k in CONFIGS}
        settings['candidates'] = {k:len(v) for k,v in tables.items()}
        trials = cases(seed, labels, tables['recurrent'], len(rules['recurrent']))
        results = {}
        for condition, (observed, audit) in trials.items():
            rows = {k:evaluate(tables[k], observed, audit, torch, suite == 'smoke')
                    for k in CONFIGS}
            if rows['all']['checks']['0']['passed'] < rows['recurrent']['checks']['0']['passed']:
                raise AssertionError('Expanded library lost an available fit')
            results[condition] = rows
        report['runs'][seed] = results
        report['seed_seconds'][seed] = round(perf_counter() - begin, 3)
        print('Finished seed', seed, 'in', report['seed_seconds'][seed], 'seconds', flush=True)
    report['totals'] = {
        c: {k:totals([r[c][k] for r in report['runs'].values()]) for k in CONFIGS}
        for c in CONDITIONS}
    report['peak_cuda_reserved_bytes'] = torch.cuda.max_memory_reserved() if torch else None
    report['seconds'] = round(perf_counter() - start, 3)
    with path.open('x') as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write('\n')
    print('Wrote', path, 'in', report['seconds'], 'seconds')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--suite', choices=SUITES, default='smoke')
    args = parser.parse_args()
    run(args.out, args.device, args.suite)
