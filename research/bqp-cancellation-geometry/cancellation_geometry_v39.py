"""Compare exact group-label sets underlying Round 38's even split."""
from dataclasses import replace
import json

from cancellation_geometry_v38 import (
    NullSpaceSearch, circuit_cases, compile_stream, coordinate_cover, discover,
    linear_support, qgap, rows, evaluate, probe_form, reverses_sign,
)


def diagnose():
    seed, phase, mask, truth = next(c for c in circuit_cases(True) if c[0] == 280914)
    n = mask.bit_count()
    cover, _, _ = coordinate_cover(phase, n)
    basis, _ = NullSpaceSearch(phase, n).discover(cover)
    plan = compile_stream(phase, n, basis)
    h = 8
    k = plan.k-h
    targets = set(range(1<<k))
    a = total = 0
    matrix = plan.initial_matrix
    for bit, linear, constant in plan.walk():
        if bit is not None:
            a ^= 1<<bit
            matrix ^= plan.matrix_deltas[bit]
        gap = qgap(rows(matrix,plan.d),linear,constant)
        if gap:
            targets.discard(a>>h)
        total += gap
    assert total == truth
    terms = linear_support(plan)
    wins = {g for g in targets if discover(plan,terms,h,g,2)[0] is not None}
    losses = targets-wins
    def constant_parities(group):
        out = {}
        for m in range(1,1<<k):
            vals = {(a&m).bit_count()%2 for a in group}
            if len(vals)==1:
                out[m] = vals.pop()
        return out
    pt, pw, pl = map(constant_parities, (targets,wins,losses))
    classifiers = {m:v for m,v in pw.items() if pl.get(m)==1-v}
    flips = [m for m in range(1,1<<k) if {a^m for a in wins} == losses]
    profile = {}
    for i in range(k):
        b = 1<<i
        pairs = [(a,a^b) for a in sorted(targets) if not a&b and (a^b) in targets]
        profile[i] = dict(pairs=len(pairs), switches=sum((a in wins)!=(other in wins)
                                                          for a,other in pairs))
    # After identifying a single-bit separator, swap only the polar part
    # between paired labels. The linear term stays native to the queried label.
    # The outer constant is immaterial to the sign of an inner derivative.
    hybrids = {}
    for i in range(k):
        if (1<<i) not in classifiers:
            continue
        delta = plan.matrix_deltas[h+i]
        swapped = replace(plan, initial_matrix=plan.initial_matrix ^ delta)
        counts = {}
        for a in sorted(targets):
            formula, _ = discover(swapped, terms, h, a, 2)
            outcome = formula is not None
            if outcome:
                for low in range(1<<h):
                    rr, linear = probe_form(swapped,terms,(a<<h)|low)
                    assert reverses_sign(rr,linear,evaluate(formula,low,2,h))
            key = f'polar_bit_{1-((a>>i)&1)}_linear_bit_{(a>>i)&1}'
            counts[key] = counts.get(key,0)+int(outcome)
        hybrids[i] = counts
    print(json.dumps(dict(hybrid_successes=hybrids,seed=seed,slow_bits=k,targets=len(targets),successful=sorted(wins),
                          unsuccessful=sorted(losses),target_parities=pt,win_parities=pw,
                          loss_parities=pl,perfect_classifiers=classifiers,
                          exchanging_translations=flips,axis_profile=profile)))
if __name__ == '__main__':
    diagnose()
