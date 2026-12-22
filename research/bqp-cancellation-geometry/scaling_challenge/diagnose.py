"""Post-score audit of the frozen plan. This file never generates a new prediction."""
from run import WIDTH, LIMIT, ROOT, generate, fingerprint, Plan
from proof_audit import flip, check_flip, audit
from collections import Counter
from fractions import Fraction as F
import csv


def main():
    seed = (ROOT/'seed.txt').read_text().strip()
    counts = Counter()
    with (ROOT/'scores.csv').open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        if row['result'] != 'abstain':
            continue
        track, n, i = row['track'], int(row['n']), int(row['i'])
        gates, o = generate(seed,track,n,i)
        assert fingerprint(gates,o) == row['sha256']
        plan = Plan(gates,o,width=WIDTH,limit=LIMIT)
        assert len(plan.keys)-1 == int(row['queries'])
        mask = flip(plan)
        flag = 'symmetry'
        if mask is None:
            report, proof = audit(plan)
            flag = report['verdict']
        else:
            assert check_flip(plan,mask)
        counts[track,flag] += 1
        counts[track,'at cap'] += bool(plan.stats['unexpanded'])
        if track in ('control','phase'):
            # All these circuits end in n-1 CX gates computing parity,
            # preceded by n Hadamards. The whole list lies in the output cone.
            assert plan.stats['gates'] == len(gates)
            cut = len(gates)-(n-1)
            counts[track,n,'entire expanded plan in parity'] += all(
                t > cut for t,x,z in plan.keys[1:LIMIT+1])
            # Follow the direct equation chain from the root. At each CX in
            # reverse, exactly one new parity bit is brought into the product.
            j = plan.target
            while j in plan.rules and len(plan.rules[j]) == 1 and plan.keys[j][0] > cut:
                j = next(iter(plan.rules[j]))
            t, x, z = plan.keys[j]
            counts[track,n,'root chain stopped inside parity'] += t > cut
            if t > cut:
                assert j > LIMIT and x == 0 and z.bit_count() < n
                counts[track,n,'max root bits'] = max(counts[track,n,'max root bits'],z.bit_count())
    for key, value in sorted(counts.items(),key=lambda x: str(x[0])):
        print(*key,value)
    print('Resource observations')
    print('Zero CPU readings',sum(float(r['cpu_ms']) == 0 for r in rows))
    print('Total wall time in workers (seconds)',round(sum(float(r['wall_ms']) for r in rows)/1000,3))
    print('Maximum resident memory (KiB)',max(int(r['rss_KiB']) for r in rows))
    print('Maximum wall ms', max(float(r['wall_ms']) for r in rows))


if __name__=='__main__':
    main()
