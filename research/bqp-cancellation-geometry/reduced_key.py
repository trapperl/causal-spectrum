"""Verify the three-copy reduction and translate sound one-copy probability bounds."""
from dataclasses import dataclass
from fractions import Fraction

from bqp_experiment_v5 import normalize
from cancellation_geometry_v69 import Certificate
from shared_threshold_reduction import comparison_reduction


# Only the lengths locate a possible source. Acceptance also requires a full gate check.
_FIXED_GATES = len(comparison_reduction([], 0)[0])
_THRESHOLD_WIDTH = 3


def decode(circuit, output):
    """Recover a densely labelled copy from any emitted circuit, up to wire renaming."""
    length, remainder = divmod(len(circuit)-_FIXED_GATES, 3)
    if length < 0 or remainder:
        return None
    gates = normalize(circuit, output, 0)
    majority_gate = gates[_THRESHOLD_WIDTH+3*length]
    if majority_gate[0] != 'CCX':
        return None
    flag = majority_gate[1]
    first = gates[_THRESHOLD_WIDTH:_THRESHOLD_WIDTH+length]
    sites = sorted({flag} | {q for gate in first for q in gate[1:]})
    dense = {q: i for i, q in enumerate(sites)}
    source = [(name, *(dense[q] for q in qs)) for name, *qs in first]
    expected, measured = comparison_reduction(source, dense[flag])
    forward, backward = {measured: output}, {output: measured}
    for a, b in zip(expected, gates):
        if a[0] != b[0]:
            return None
        for u, v in zip(a[1:], b[1:]):
            if forward.setdefault(u, v) != v or backward.setdefault(v, u) != u:
                return None
    return source, dense[flag]


def majority(p):
    return p*p*(3-2*p)


@dataclass(frozen=True)
class KeyResult:
    source: Certificate
    wrapped: Certificate | None = None

    @property
    def zero(self):
        lo, hi = majority(self.source.lower), majority(self.source.upper)
        if self.wrapped is not None:
            lo = max(lo, Fraction(8*self.wrapped.lower-1, 6))
            hi = min(hi, Fraction(8*self.wrapped.upper-1, 6))
        return lo, hi

    @property
    def three(self):
        lo, hi = self.zero
        return 1-hi, 1-lo

    @property
    def likelier(self):
        """Compare the keys for a source promised to have p <= 1/3 or p >= 2/3."""
        lo, hi = self.zero
        if lo > Fraction(1, 2):
            return 0
        if hi < Fraction(1, 2):
            return 3
        possible_no = lo <= Fraction(7, 27)
        possible_yes = hi >= Fraction(20, 27)
        if possible_no != possible_yes:
            return 0 if possible_yes else 3
        return None

    def comparison(self):
        # These bounds hold without assuming a promise on the source.
        lo, hi = self.zero
        return Certificate('verified key preparation using '+self.source.method,
                           Fraction(1, 8)+Fraction(3, 4)*lo,
                           Fraction(1, 8)+Fraction(3, 4)*hi)
