"""Post-score sensitivity to the mix of whole, single-family cohorts in 138."""
from fractions import Fraction
from hashlib import sha256
import json
from math import isclose, sqrt
from pathlib import Path


def check(ok):
    if not ok:
        raise ValueError('Inconsistent 138 evidence')


def verify(group, budgets):
    """Check the primary contrasts from budget means and stored integer moments."""
    n, unit = group['blocks'], group['unit']
    check(n == 128 and set(budgets) == {'8', '16', '24'})
    for name, total in group['perfect'].items():
        check(total == sum(b['perfect'][name] for b in budgets.values()))
    for name, mean in group['mean'].items():
        check(isclose(mean, sum(b['mean'][name] for b in budgets.values())/3))
    tests = {}
    for name in ('direct_fit', 'learned', 'disagreement'):
        stats = group['versus'][name]
        total = sum(b['versus'][name]['total'] for b in budgets.values())
        baseline = round(group['mean'][name]*n*unit)
        check(total == stats['total'] and baseline > 0)
        mean = Fraction(total, n*unit)
        variance = (stats['squares']-Fraction(total**2, n))/(n-1)/n/unit**2
        check(isclose(mean, stats['saved']) and isclose(sqrt(variance), stats['se'])
              and isclose(mean, group['mean'][name]-group['mean']['augmented'])
              and isclose(total/baseline, stats['fraction']))
        tests['clear_'+name] = mean > 0 and mean**2 > 4*variance
        if name != 'direct_fit':
            tests['one_percent_'+name] = 100*total >= baseline
    return tests


def analyze(doc):
    r = doc['result']
    payload = json.dumps(r, sort_keys=True, separators=(',', ':'), allow_nan=False)
    check(sha256(payload.encode()).hexdigest() == doc['sha256'] and r['study'] == 138 and not r['pilot'])
    streams = r['streams']
    mixed = streams['mixed']
    checks = dict(within=verify(r['within'], r['within_quotas']),
                  mixed=verify(mixed['pooled'], mixed['quotas']))
    check(r['decision'] == dict(checks=checks, passed=all(all(v.values()) for v in checks.values())))

    def difference(pooled):
        # Joint error minus augmented error, each averaged over all three quotas.
        return Fraction(pooled['versus']['joint']['total'], pooled['unit']*pooled['blocks'])

    delta = {k: difference(s['pooled']) for k, s in streams.items() if k != 'mixed'}
    check(len(delta) == 6 and sum(delta.values())/6 == difference(r['within']))
    for name, d in delta.items():
        print(f'{name:10s} {float(d):+8.4f}')
    familiar = delta.pop('familiar')
    rest = sum(delta.values())/len(delta)
    print(f'Other five equally weighted {float(rest):+.4f}')
    # Change the frequency of familiar cohorts, keeping the other five equally likely.
    if familiar != rest:
        p = -rest/(familiar-rest)
        if 0 <= p <= 1:
            print(f'Equal mean costs at familiar share {p} ({float(p):.2%})')


if __name__ == '__main__':
    analyze(json.loads(Path('results/138-value/summary.json').read_bytes()))
