"""Learn an unknown three-action response from a bounded set of reset probes."""
from itertools import count, product
from operator import index

from discovery_policy import ACTIONS, output

MAX_STATES = 64


class _Limit(Exception):
    """No more budget to finish the table or no more space for states."""


def _words():
    for length in count():
        yield from product(ACTIONS, repeat=length)


def _proposals(observe):
    """Refine a discovery-policy observation table until the budget interrupts.

    Closure probes can be longer than the breadth-first sequence currently
    being checked. Reuse them when that sequence later reaches the same word.
    Only yield machines whose transition tables are complete.
    """
    access, tests = [()], [()]
    while True:
        def signature(prefix):
            return tuple(observe(prefix+tail) for tail in tests)
        names = {signature(w): i for i,w in enumerate(access)}
        edges = []
        for w in access:
            row = []
            for action in ACTIONS:
                child = w+(action,)
                key = signature(child)
                if key not in names:
                    if len(access) >= MAX_STATES:
                        raise _Limit
                    names[key] = len(access)
                    access.append(child)
                row.append(names[key])
            edges.append(row)
        rule = dict(next=edges, out=[observe(w) for w in access])
        yield rule

        # The shortest observed failure separates a representative and a
        # prefix it could not replace. Find a suffix exposing that difference.
        failed = next(w for w in _words() if observe(w)!=output(rule,w))
        q = 0
        for j,a in enumerate(failed):
            nxt = edges[q][a]
            tail = failed[j+1:]
            if observe(access[q]+(a,)+tail)!=observe(access[nxt]+tail):
                assert tail not in tests
                tests.append(tail)
                break
            q = nxt
        else:
            raise AssertionError('A counterexample needs a separating continuation')


def cold(ask,budget):
    """Return (machine, number of distinct probes) without reading a prior bank.

    ask receives a tuple of local action IDs and returns one majority bit.
    Select the complete proposal with the fewest disagreements on this same
    cache, breaking ties toward fewer states. Validation is external.
    """
    if isinstance(budget,bool) or index(budget)<1:
        raise ValueError('Expected a positive integer probe budget')
    samples = {}
    def observe(word):
        if word not in samples:
            if len(samples)>=budget:
                raise _Limit
            bit = index(ask(word))
            if bit not in (0,1):
                raise ValueError('Expected one binary observation per word')
            samples[word] = bit
        return samples[word]

    proposals = [dict(next=[[0,0,0]],out=[observe(())])]
    try:
        proposals.extend(_proposals(observe))
    except _Limit:
        pass
    def rank(rule):
        missed = sum(output(rule,w)!=v for w,v in samples.items())
        return missed,len(rule['out'])
    return min(proposals,key=rank),len(samples)
