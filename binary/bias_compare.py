"""Check a scale run against the CPU reference, including all winner digests."""
import argparse
import json
from pathlib import Path


def require(ok, what):
    if not ok:
        raise ValueError(f'Scale result mismatch in {what}')


def compare(reference, report):
    settings = report['settings']
    mode, device = settings['suite'], settings['device']
    require(mode in ('smoke', 'batch'), 'suite')
    require(device in ('cpu', 'cuda'), 'device')
    require(reference['settings']['device'] == 'cpu', 'reference device')
    require(reference['bank_sha256'] == report['bank_sha256'], 'bank')
    def shared(d):
        return {k: v for k, v in d.items() if k not in ('device', 'cuda_allocator_cap_bytes')}
    require(shared(settings) == shared(reference['settings']), 'settings')
    seeds = settings['seeds']
    require(set(report['runs']) == set(reference['runs']) == set(map(str, seeds)), 'seeds')
    checks = 0
    for key in [str(s) for s in seeds] + ['totals']:
        totals = key == 'totals'
        ref = reference['totals'] if totals else reference['runs'][key]
        run = report['totals'] if totals else report['runs'][key]
        require(set(ref) == set(run) == set(settings['conditions']), key)
        for cond in ref:
            require(set(ref[cond]) == set(run[cond]) == {'all', 'recurrent'}, key)
            for bank in ref[cond]:
                expected = ref[cond][bank].copy()
                if not totals:
                    require(len(expected['winner_sha256']) == 64, 'winner digest')
                    checks += expected['episodes']
                expected['cpu_gpu_checks'] = (expected['episodes']
                                              if device == 'cuda' and mode == 'smoke' else 0)
                require(run[cond][bank] == expected, f'{key} {cond} {bank}')
    return checks


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--result', type=Path, required=True)
    args = p.parse_args()
    n = compare(json.loads(args.reference.read_text()), json.loads(args.result.read_text()))
    print(f'All settings, counts and winner digests agree across {n:,} selections.')
