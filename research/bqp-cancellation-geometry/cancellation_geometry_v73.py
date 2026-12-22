"""Certify a readout from an interior basis amplitude and its outgoing probability."""
from collections import defaultdict
from dataclasses import asdict
from fractions import Fraction
import json
from math import isqrt
import sys

from bqp_experiment_v5 import normalize
from cancellation_geometry_v69 import Certificate
from cancellation_geometry_v71 import decide as observable
from cancellation_geometry_v72 import amplitude_mass, fallback as old_fallback


def prefix_matches(word):
    """Z-algorithm. Entry j is the common prefix length with word[j:]."""
    matches = [0] * len(word)
    left = right = 0
    for j in range(1, len(word)):
        length = min(right - j, matches[j-left]) if j < right else 0
        while j+length < len(word) and word[length] == word[j+length]:
            length += 1
        matches[j] = length
        if j+length > right:
            left, right = j, j+length
    return matches


def score_changes(gates):
    """Per-gate differences of the sum of per-wire reversed-prefix scores."""
    traces = defaultdict(list)
    for i, gate in enumerate(gates):
        for q in gate[1:]:
            traces[q].append((i, gate))
    changes = [0] * (len(gates) + 1)
    for trace in traces.values():
        seq = [g for _, g in trace]
        z = prefix_matches(seq + [None] + seq[::-1])
        previous = 0
        for k, (i, _) in enumerate(trace, 1):
            score = min(k//2, z[2*len(seq)+1-k])
            changes[i+1] += score - previous
            previous = score
    return changes


def cuts(gates):
    """Rank serial cuts by reversed initial gate sequences on each wire."""
    changes = score_changes(gates)
    score = 0
    ranks = []
    for i in range(1, len(gates)):
        score += changes[i]
        if score:
            ranks.append((score, i))
    # A local plateau often covers gates on disjoint wires. Prefer the earlier cut.
    ordered = sorted(ranks, key=lambda pair: (-pair[0], pair[1]))
    chosen = []
    for _, i in ordered:
        if all(abs(i-j) > 2 for j in chosen):
            chosen.append(i)
            if len(chosen) == 3:
                break
    return chosen


def outgoing(gates, initial, output, *, max_states=256, max_work=100000):
    """Compute the suffix on one basis vector, with a strict support/work budget."""
    state = {initial: 1}
    h = work = 0
    for name, *qs in gates:
        work += len(state) * (2 if name == 'H' else 1)
        if work > max_work:
            return None
        target = 1 << qs[-1]
        if name == 'H':
            new = defaultdict(int)
            for b, a in state.items():
                new[b & ~target] += a
                new[b | target] += -a if b & target else a
            state = {b: a for b, a in new.items() if a}
            h += 1
            if len(state) > max_states:
                return None
        else:
            mask = sum(1 << q for q in qs[:-1])
            state = {(b ^ target if b & mask == mask else b): a for b, a in state.items()}
    return Fraction(sum(a*a for b, a in state.items() if b & (1 << output)), 1 << h)


def projected_mass(m, q):
    """Conservative lower bound using the angle between a state and a subspace."""
    if m + q <= 1:
        return Fraction(0)
    a, b = m*q, (1-m)*(1-q)
    product = a*b
    scaled = product.numerator << 96
    k = isqrt(scaled // product.denominator)
    if k*k*product.denominator < scaled:
        k += 1
    return max(Fraction(0), a+b-2*Fraction(k, 1 << 48))


def transport(gates, output, initial, *, evidence=None):
    lo, hi = Fraction(0), Fraction(1)
    for i in cuts(gates):
        q = outgoing(gates[i:], initial, output)
        if q is None:
            continue
        m = amplitude_mass(gates[:i], initial, initial)
        if m is None:
            continue
        lo = max(lo, projected_mass(m, q))
        hi = min(hi, 1-projected_mass(m, 1-q))
        if evidence is not None:
            evidence.append((i, m, q, lo, hi))
        method = 'interior deterministic suffix' if q in (0, 1) else 'interior mixed suffix'
        cert = Certificate(method, lo, hi, cut=i)
        if cert.label != 'UNRESOLVED':
            return cert
    return Certificate('interior inconclusive', lo, hi)


def fallback(gates, output, initial):
    interval = transport(gates, output, initial)
    if interval.label != 'UNRESOLVED':
        return interval
    other = old_fallback(gates, output, initial)
    return Certificate(other.method, max(interval.lower, other.lower), min(interval.upper, other.upper))


def decide(circuit, output=0, initial=0):
    gates = normalize(circuit, output, initial)
    return observable(gates, output, initial, fallback=fallback)


if __name__ == '__main__':
    p = json.load(sys.stdin)
    ans = decide(p['gates'], p.get('output', 0), p.get('initial', 0))
    print(json.dumps(dict(label=ans.label, **asdict(ans)), default=str))
