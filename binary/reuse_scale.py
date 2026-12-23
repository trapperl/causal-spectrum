"""Offline false-acceptance benchmark for larger banks of binary discoveries.

The search sees 24 random labels, chooses a minimum-error rule, then checks
that rule against the same labels and against 24 independent ones. GPU use
is opt-in. Each multiply accumulates 24 signed unit products in float32, so
all dot products are exactly representable. Ties go to the first candidate.
"""
import argparse
from itertools import combinations
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np

from discovery_policy import output
from reuse_bank import DEFAULT as BANK


PROBES = 24
BATCH = 256
PARITY = 16
MAX_ERRORS = 1
CONFIGS = ('recurrent', 'all')


def revision():
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', '--verify', 'HEAD'], cwd=BANK.parent,
            stderr=subprocess.DEVNULL, text=True, timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def data(seed, n):
    rng = np.random.default_rng([88620, seed])
    words = {}
    while len(words) < 2*PROBES:
        w = tuple(rng.integers(3, size=int(rng.integers(5, 21))).tolist())
        words[w] = None
    # The same episodes and words are used in both bank conditions.
    labels = rng.integers(2, size=(n, 2*PROBES), dtype=np.int8)
    return list(words), labels


def responses(rules, words):
    """Match reuse_policy.Library order without building its 512-word pool."""
    n = len(rules)
    bits = np.array([[output(r, w) for w in words] for r in rules], np.int8)
    table = np.empty((2+2*n+5*n*(n-1), len(words)), np.int8)
    table[0], table[1] = 0, 1
    table[2:2+n], table[2+n:2+2*n] = bits, 1-bits
    gates = [g for g in range(16) if g not in (0, 3, 5, 10, 12, 15)]
    lut = np.array([[(g >> k) & 1 for k in range(4)] for g in gates], np.int8)
    offset = 2+2*n
    for i, j in combinations(range(n), 2):
        table[offset:offset+10] = lut[:, 2*bits[i]+bits[j]]
        offset += 10
    assert offset == len(table)
    return table


def winners(table, labels, torch):
    """Only fitting columns cross the selection boundary."""
    x = (2*table-1).astype(np.float32)
    y = (2*labels-1).astype(np.float32)
    if torch is not None:
        x = torch.from_numpy(x).to('cuda')
    for lo in range(0, len(y), BATCH):
        batch = y[lo:lo+BATCH]
        if torch is None:
            yield (batch @ x.T).argmax(axis=1)
        else:
            batch = torch.from_numpy(batch).to('cuda')
            yield (batch @ x.T).argmax(dim=1).cpu().numpy()


def evaluate(table, labels, torch, smoke):
    fit = table[:, :PROBES]
    probes = labels[:, :PROBES]
    ids = np.concatenate(list(winners(fit, probes, torch)))
    # Independent integer check covers the first 16 decisions per bank and seed.
    for i, row in enumerate(probes[:PARITY]):
        best = np.count_nonzero(fit != row, axis=1).argmin()
        if best != ids[i]:
            raise AssertionError('Winner differs from integer Hamming search')
    if torch is not None and smoke:
        cpu = np.concatenate(list(winners(fit, probes, None)))
        np.testing.assert_array_equal(ids, cpu)
    errors = (table[ids]!=labels).reshape(len(ids), 2, PROBES).sum(axis=2)
    return dict(episodes=len(ids), candidates=len(fit),
                fit_signatures=len(np.unique(np.packbits(fit, axis=1), axis=0)),
                reused_pass=int((errors[:, 0]<=MAX_ERRORS).sum()),
                fresh_pass=int((errors[:, 1]<=MAX_ERRORS).sum()),
                fit_errors=int(errors[:, 0].sum()), fresh_errors=int(errors[:, 1].sum()),
                integer_checks=min(len(ids), PARITY),
                cpu_gpu_checks=len(ids) if torch is not None and smoke else 0)


def run(out, device, smoke):
    start = perf_counter()
    torch = None
    versions = dict(python=platform.python_version(), numpy=np.__version__)
    if device == 'cuda':
        try:
            import torch
        except ImportError:
            raise SystemExit('CUDA mode requires CUDA-enabled PyTorch.') from None
        if not torch.cuda.is_available():
            raise SystemExit('PyTorch cannot access CUDA.')
        # Bound this process's allocator independently of card capacity.
        capacity = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, 2**31/capacity), 0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats()
        versions.update(torch=str(torch.__version__), cuda=torch.version.cuda,
                        gpu=torch.cuda.get_device_name(0))
    seeds = [90] if smoke else [91, 92, 93, 94, 95]
    episodes = 1024 if smoke else 65536
    bank = json.loads(BANK.read_text())['entries']
    rules = dict(recurrent=[e['rule'] for e in bank if len(e['worlds'])>=2],
                 all=[e['rule'] for e in bank])
    settings = dict(device=device, smoke=smoke, seeds=seeds, episodes_per_seed=episodes,
                    batch=BATCH, fit_probes=PROBES, validation_probes=PROBES,
                    maximum_errors=MAX_ERRORS, rule_counts={k:len(v) for k,v in rules.items()},
                    chance_fresh_pass=(PROBES+1)/2**PROBES)
    report = dict(commit=revision(), settings=settings, versions=versions, runs={}, totals={})
    for seed in seeds:
        words, labels = data(seed, episodes)
        results = {}
        for name in CONFIGS:
            table = responses(rules[name], words)
            results[name] = evaluate(table, labels, torch, smoke)
            print(seed, name, results[name], flush=True)
        if results['all']['reused_pass'] < results['recurrent']['reused_pass']:
            raise AssertionError('Larger bank lost a fitting candidate')
        report['runs'][seed] = results
    for name in CONFIGS:
        totals = {k:sum(r[name][k] for r in report['runs'].values()) for k in
                  ('episodes','reused_pass','fresh_pass','fit_errors','fresh_errors',
                   'integer_checks','cpu_gpu_checks')}
        for key in ('reused', 'fresh'):
            totals[key+'_rate'] = totals[key+'_pass']/totals['episodes']
        report['totals'][name] = totals
        print(name, totals, flush=True)
    if torch is not None:
        report['peak_cuda_reserved_bytes'] = torch.cuda.max_memory_reserved()
    report['seconds'] = round(perf_counter()-start, 3)
    out.mkdir(parents=True, exist_ok=True)
    (out/'summary.json').write_text(json.dumps(report, sort_keys=True, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu','cuda'), default='cpu')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    run(args.out, args.device, args.smoke)
