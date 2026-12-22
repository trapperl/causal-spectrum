"""Reconstruct inputs, check digests and evaluate the frozen outputs using separate mathematics."""
from run import ROOT, inputs, generate, fingerprint, sha
from fractions import Fraction as F
from collections import Counter
from statistics import median
from pathlib import Path
from bqp_experiment_v5 import reference
from blind_scaling import dense
import csv
import numpy as np


def stream_oracle(g, n, o):
    """Contract density matrices while retiring wires. All arithmetic is integral."""
    last = {q:j for j,t in enumerate(g) for q in t[1:]}
    assert set(last) == set(range(n))
    last[o] = len(g)
    live, h, peak = [], 0, 0
    rho = np.array([[1]], dtype=object)
    for j, (gate, *qs) in enumerate(g):
        for q in qs:
            if q not in live:
                d = len(rho)
                pad = np.zeros((d*2,d*2), dtype=object)
                pad[:d,:d] = rho
                rho = pad
                live.append(q)
        peak = max(peak, len(live))
        assert len(live) <= 4
        t = 1 << live.index(qs[-1])
        ix = np.arange(len(rho))
        if gate == 'H':
            h += 1
            signs = np.where(ix & t, -1, 1)
            rho = rho[ix ^ t,:] + signs[:,None]*rho
            rho = rho[:,ix ^ t] + signs[None,:]*rho
        else:
            assert gate in ('CX','CCX','X')
            controls = sum(1 << live.index(q) for q in qs[:-1])
            perm = np.where((ix & controls)==controls, ix ^ t, ix)
            rho = rho[np.ix_(perm,perm)]
        for q in qs:
            if last[q] == j:
                bit = 1 << live.index(q)
                zero = np.array([r for r in range(len(rho)) if not r & bit])
                one = zero | bit
                rho = rho[np.ix_(zero,zero)]+rho[np.ix_(one,one)]
                live.remove(q)
    assert live == [o] and rho.trace() == (1 << h)
    return F(int(rho[1,1]), 1 << h), peak


def toggle(poly, term):
    if term in poly:
        poly.remove(term)
    else:
        poly.add(term)


def average(poly):
    """Exact mean of a Boolean quadratic sign by eliminating two variables at a time."""
    scale = F(1)
    while True:
        pair = next((t for t in poly if len(t)==2), None)
        if pair is None:
            if any(poly):
                return F(0)
            return -scale if frozenset() in poly else scale
        a, b = tuple(pair)
        la, lb, rest = [], [], set()
        for term in poly-{pair}:
            if a in term:
                la.append(term-{a})
            elif b in term:
                lb.append(term-{b})
            else:
                rest.add(term)
        for x in la:
            for y in lb:
                toggle(rest, x | y)
        poly = rest
        scale /= 2


def phase_oracle(g, n, o):
    """Parse the native list. No access to generation choices or intended biases."""
    obs = {o}
    for name, c, t in reversed(g[-(n-1):]):
        assert name == 'CX'
        if t in obs:
            obs.symmetric_difference_update({c})
    assert obs == set(range(n))
    for layer in (g[:n],g[-(2*n-1):-(n-1)]):
        assert set(layer)=={('H',q) for q in range(n)}
    middle = g[n:-(2*n-1)]
    assert len(middle)%3 == 0
    delta = set()
    for j in range(0,len(middle),3):
        first, op, last = middle[j:j+3]
        assert first == last == ('H',op[-1])
        assert op[0] in ('X','CX','CCX')
        # Expand m(x+obs)+m(x). Every nonempty subset of displaced
        # factors can supply a constant instead of its original variable.
        term = frozenset(op[1:])
        active = sorted(term & obs)
        for mask in range(1,1<<len(active)):
            toggle(delta, term-{x for i,x in enumerate(active) if mask >> i & 1})
    assert all(len(t)<=2 for t in delta)
    return (1-average(delta))/2, len(delta)


def validate(seed):
    count = Counter()
    for n in (6, 8, 10):
        for kind in ('phase','stream','control'):
            for i in range(8):
                g,o = generate(seed+'-oracle-unit-test',kind,n,i)
                oracle = stream_oracle if kind=='stream' else phase_oracle
                assert oracle(g,n,o)[0] == reference(g,o)[0]
                count[kind] += 1
    print('Small independent state-vector cross-checks',dict(count),flush=True)


def classify(lo, hi):
    a, b = F(1,3), F(2,3)
    if lo > a and hi < b:
        return 'GAP'
    if hi < b:
        return 'NO'
    if lo > a:
        return 'YES'
    return 'UNRESOLVED'


def summary(rows):
    print('track n total promise right wrong abstain gap gap_conditional gap_definite invalid failures capped exact median_queries median_cpu_ms median_RSS_MiB max_RSS_MiB')
    groups = [(k,n) for k,n,i in inputs() if not i]
    groups += [(k,0) for k in ('dense','control','phase','stream','all')]
    for k,n in groups:
        r = [x for x in rows if (not n or int(x['n'])==n) and (k=='all' or x['track']==k)]
        counts = Counter(x['result'] for x in r)
        gap = sum(x['label']=='GAP' for x in r)
        ok = [x for x in r if x['queries']]
        print(k, n or 'all',len(r),len(r)-gap, counts['right'],counts['wrong'],counts['abstain'],gap,
              counts['conditional_gap'],counts['known_gap'],sum(x['invalid'] for x in r),
              len(r)-len(ok),sum(int(x['queries'])>int(x['expanded']) for x in ok),
              sum(x['low']==x['high'] for x in ok),
              median(int(x['queries']) for x in ok) if ok else '-',
              round(median(float(x['cpu_ms']) for x in ok),2) if ok else '-',
              round(median(int(x['rss_KiB']) for x in ok)/1024,1) if ok else '-',
              round(max(int(x['rss_KiB']) for x in ok)/1024,1) if ok else '-')
    print('True labels',dict(Counter(x['label'] for x in rows)))
    print('Streaming peak active verifier wires',max(x['oracle_stat'] for x in rows if x['track']=='stream'))
    print('Dense cross-checks',sum(x['track']=='dense' and int(x['n'])<=12 for x in rows))
    print('Overall pass',all(x['queries'] and not x['invalid'] and x['result'] not in
          ('wrong','abstain') for x in rows) and all(
          any(x['track']==k and int(x['n'])==n and x['label']!='GAP' for x in rows)
          for k,n,i in inputs() if i==0))


def main():
    seed = (ROOT/'seed.txt').read_text().strip()
    rows = []
    for line in (ROOT/'predictions.sha256').read_text().splitlines():
        digest, name = line.split()
        path = ROOT/name
        assert sha(path.read_bytes()) == digest
        print('Verified',name,digest)
        with path.open() as f:
            rows.extend(csv.DictReader(f))
    assert len(rows) == len(list(inputs())) == 440
    validate(seed)
    scored = []
    for row, (kind,n,i) in zip(rows, inputs(), strict=True):
        assert (row['track'],int(row['n']),int(row['i'])) == (kind,n,i)
        g,o = generate(seed,kind,n,i)
        assert row['sha256']==fingerprint(g,o)
        assert len(g)==int(row['gates'])
        if kind == 'dense':
            p = dense(g,n,o)
            if n <= 12:
                assert reference(g,o)[0]==p
            stat = 1<<n
        elif kind == 'stream':
            p,stat = stream_oracle(g,n,o)
        else:
            p,stat = phase_oracle(g,n,o)
        assert 0 <= p <= 1
        label = 'NO' if 3*p<=1 else 'YES' if 3*p>=2 else 'GAP'
        call = row['call']
        invalid = False
        if row['queries']:
            lo,hi = F(row['low']),F(row['high'])
            invalid = not (0<=lo<=p<=hi<=1) or classify(lo,hi)!=call
            # A binary call outside the promise has to be conditional.
            if label=='GAP' and call in ('YES','NO'):
                invalid |= (hi<=F(1,3) or lo>=F(2,3))
        if label=='GAP':
            verdict = 'conditional_gap' if call in ('NO','YES') else 'known_gap' if call=='GAP' else 'gap'
        else:
            verdict = 'right' if call==label else 'wrong' if call in ('YES','NO','GAP') else 'abstain'
        row.update(label=label,probability=str(p),result=verdict,invalid=int(invalid),oracle_stat=stat)
        scored.append(row)
    with (ROOT/'scores.csv').open('w') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(scored)
    summary(scored)


if __name__=='__main__':
    main()
