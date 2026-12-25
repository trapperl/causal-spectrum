"""Cross-check 137 using only the published totals and paired moments."""
from hashlib import sha256
import json
from math import isclose, sqrt
from pathlib import Path


def require(condition):
    if not condition:
        raise ValueError('Inconsistent 137 summary')


def check(result):
    """Reconstruct absolute costs from random spending and the signed differences."""
    families = result['family_order']
    rules = result['rule_order']
    streams = result['streams']
    require(result['study'] == 137 and not result['pilot'] and result['scale'] == 4
            and result['batch'] == 32 and result['quotas'] == [8, 16, 24]
            and len(families) == 6 and len(rules) == 7)
    checks, diagnostics = {}, {}
    for setting, names in [('within', families), ('mixed', ['mixed'])]:
        rows = [streams[k] for k in names]
        require(all(r['worlds'] == 4096 for r in rows))
        n = len(rows)*4096
        pooled, budgets = ((result['within'], result['within_quotas']) if setting == 'within'
                           else (rows[0]['pooled'], rows[0]['quotas']))
        changes = {name: 0 for name in rules[1:]}
        totals = {name: 0 for name in rules+['random']}
        for q in (8, 16, 24):
            parts = [r['quotas'][str(q)] for r in rows]
            sub = budgets[str(q)]
            for p in parts:
                require(p['overlap'][0] == 128*q and all(sum(v) == 128*q for v in p['by_family']))
            for j, name in enumerate(rules[1:], 1):
                changes[name] += sum(128*q-p['overlap'][j] for p in parts)
            # Quarter errors, including all worlds in each cohort.
            random = sum((4-q//8)*r['none']+(q//8)*r['all'] for r in rows)
            learned = random-sub['versus']['random']['total']
            for name in totals:
                delta = 0 if name == 'learned' else sub['versus'][name]['total']
                value = learned+delta
                require(isclose(value/(4*n), sub['mean'][name], abs_tol=1e-10)
                        and isclose(value/(4*n), sum(p['mean'][name] for p in parts)/len(parts)))
                totals[name] += value

        count, unit = pooled['blocks'], pooled['unit']
        require(count == 128 and count*unit == 12*n)
        checks[setting], swaps = {}, {}
        for name, total in totals.items():
            require(isclose(total/(12*n), pooled['mean'][name]))
            if name == 'learned':
                continue
            c = pooled['versus'][name]
            s = total-totals['learned']
            # Sample variance of block differences, divided by block count.
            var = (c['squares']-s*s/count)/(count-1)/count/unit**2
            require(s == c['total'] and isclose(c['saved'], s/(12*n))
                    and isclose(c['fraction'], s/total) and isclose(c['se'], sqrt(var))
                    and c['one_percent'] == (100*s >= total)
                    and c['clear'] == (s/(12*n) > 2*sqrt(var)))
            checks[setting][name] = c['one_percent'] and c['clear']
            if name in changes:
                # The common observations cancel. Count a replacement at each affected quota.
                require(s % 4 == 0)
                d = changes[name]
                swaps[name] = dict(replacements=d, saved=s//4, per_change=s/(4*d) if d else None)
        means = pooled['mean']
        room = means['random']-means['oracle']
        diagnostics[setting] = dict(spending=n*3//2, comparisons=swaps,
                                    recovered=(means['random']-means['learned'])/room if room else None)
    require(result['decision'] == dict(checks=checks, passed=all(all(v.values()) for v in checks.values())))
    return diagnostics


if __name__ == '__main__':
    doc = json.loads(Path('results/137-allocation/summary.json').read_bytes())
    payload = json.dumps(doc['result'], sort_keys=True, separators=(',', ':'), allow_nan=False)
    require(sha256(payload.encode()).hexdigest() == doc['sha256'])
    print(json.dumps(check(doc['result']), indent=2))
