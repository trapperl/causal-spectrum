"""Tiny finite-law oracle. No model imports or fitted parameters.

All states have the same present readout and action menu. rows[s][a] lists
[first observation, second observation, successor, multiplicity]. A row with
positive mass specifies the *entire* law. Null, empty and zero-total rows are
unobserved. Only one-step fixtures permit incomplete tables here.
"""

from collections import Counter
from itertools import combinations
from math import gcd


def _row(edges, roles):
    mass = Counter()
    for x, y, successor, count in edges or ():
        if type(count) is not int or count < 0:
            raise ValueError("invalid multiplicity")
        if count:
            mass[x, y, roles[successor]] += count
    if not mass:
        return None
    scale = gcd(*mass.values())
    return tuple(sorted((key, weight // scale) for key, weight in mass.items()))


def _answer(rows, horizon):
    states = range(len(rows))
    roles = [0 for _ in states]
    signatures = [() for _ in states]
    for _ in range(horizon):
        signatures = [tuple(_row(edges, roles) for edges in menu) for menu in rows]
        # Every incomplete state stays addressable by its own original ID.
        first = {}
        roles = []
        for s, sig in enumerate(signatures):
            if None in sig and horizon > 1:
                raise ValueError("incomplete multi-step table outside fixture scope")
            roles.append(s if None in sig else first.setdefault(sig, s))

    relations = []
    for i, j in combinations(states, 2):
        pairs = zip(signatures[i], signatures[j], strict=True)
        if any(a is not None and b is not None and a != b for a, b in pairs):
            relations.append("different")
        elif roles[i] == roles[j]:
            relations.append("same")
        else:
            relations.append("unknown")
    groups = {}
    residual = []
    for s, r in enumerate(roles):
        members = groups.setdefault(r, [])
        residual.append(len(members))
        members.append(s)
    if any(groups[roles[s]][residual[s]] != s for s in states):
        raise RuntimeError("residual failed to recover a spelling")
    return dict(role=roles, residual=residual, members=list(groups.values()),
                relations=relations)


def cases():
    """Return (public JSON request, expected JSON reply) pairs in fixed order."""
    tests = []

    def add(rows, horizon, role, unknown=()):
        reply = _answer(rows, horizon)
        expected = ["unknown" if (i, j) in unknown else
                    "same" if role[i] == role[j] else "different"
                    for i, j in combinations(range(len(role)), 2)]
        if reply["role"] != role or reply["relations"] != expected:
            raise RuntimeError("finite-law oracle disagrees with hand partition")
        tests.append((dict(op="roles", rows=rows, horizon=horizon), reply))

    def one(next_state, x=0, y=0):
        return [[x, y, next_state, 1]]

    # States 0 and 1 first disagree after action 0 followed by action 1.
    delayed = [[one(2), one(0)], [one(3), one(1)],
               [one(2), one(2, 1)], [one(3), one(3)]]
    add(delayed, 0, [0, 0, 0, 0])
    add(delayed, 1, [0, 0, 2, 0])
    add(delayed, 2, [0, 1, 2, 1])

    # Both the immediate joint output and the successor class have identical
    # marginal laws. Only their association tells the first two states apart.
    linked = [[[[0, 0, 2, 1], [1, 0, 3, 1]]],
              [[[0, 0, 3, 1], [1, 0, 2, 1]]],
              [one(2, 0, 1)], [one(3, 1, 1)]]
    add(linked, 1, [0, 0, 2, 3])
    add(linked, 2, [0, 1, 2, 3])

    # The component bits are individually fair. Duplicate transitions and
    # transitions into equivalent successors must coalesce before comparison.
    joint = [[[[0, 0, 0, 1], [1, 1, 0, 1]]],
             [[[0, 1, 1, 3], [1, 0, 1, 3]]],
             [[[0, 0, 2, 2], [0, 0, 2, 3], [1, 1, 0, 5]]],
             [[[1, 1, 2, 7], [0, 0, 0, 7]]],
             [[[1, 0, 4, 1], [0, 1, 1, 1]]]]
    add(joint, 2, [0, 1, 0, 0, 1])

    # The normalized probabilities differ by 1 / ((2n+1)(2n+3)).
    n = 1 << 32
    close = [[[[0, 0, 0, n], [1, 0, 0, n+1]]],
             [[[0, 0, 1, n+1], [1, 0, 1, n+2]]]]
    add(close, 1, [0, 1])

    # The first action separates state 2 from every other state even when
    # their second action is unknown. Unknown never authorizes a substitution.
    partial = [[one(0), one(0, 1)], [one(1), None],
               [one(2, 1), one(2)], [one(3), [[0, 0, 3, 0]]],
               [one(4), one(4, 1)], [one(5), []]]
    add(partial, 1, [0, 1, 2, 3, 0, 5],
        {(0, 1), (0, 3), (0, 5), (1, 3), (1, 4), (1, 5), (3, 4), (3, 5), (4, 5)})
    return tests
