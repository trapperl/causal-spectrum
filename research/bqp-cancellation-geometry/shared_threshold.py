"""Recognize two ripple comparisons of uniform words by checking local truth tables."""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction

from bqp_experiment_v5 import normalize
from cancellation_geometry_v69 import Certificate


def _stage(root, flag, definitions, fair):
    """Recover ordered operands of one update with its incoming flag treated as free."""
    previous = definitions[root][0]
    stack = [root]
    seen = set()
    leaves = set()
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        wire, born = node
        if node == previous:
            continue
        if wire in fair:
            leaves.add(node)
            if len(leaves) > 2:
                return None
        elif wire == flag and node != root:
            return None
        elif born:
            stack.extend(definitions[node])
    if len(leaves) != 2:
        return None
    left, right = sorted(leaves)
    values = {previous: 0b10101010, left: 0b11001100, right: 0b11110000}
    for node in sorted(seen, key=lambda n: n[1]):
        if node in values:
            continue
        if not node[1]:
            values[node] = 0
            continue
        old, *controls = definitions[node]
        toggle = 0xff
        for control in controls:
            toggle &= values[control]
        values[node] = values[old] ^ toggle
    # Row bits (old flag, left bit, right bit), in increasing significance.
    # Equal bits preserve the old flag; unequal bits select the right bit.
    for a, b in ((left, right), (right, left)):
        expected = values[previous] ^ ((values[a] ^ values[b]) & (values[previous] ^ values[b]))
        if values[root] == expected:
            return a, b
    return None


def _comparison(flag, writes, definitions, fair, death, end):
    pairs = []
    for node in writes[flag]:
        pair = _stage(node, flag, definitions, fair)
        if pair is None:
            return None
        pairs.append(pair)
    if not pairs:
        return None
    operands = [v for pair in pairs for v in pair]
    if len({q for q, _ in operands}) != len(operands):
        return None
    # All sampled bit versions must coexist at one time of joint uniformity.
    cut = max(v[1] for v in operands)
    if any(cut >= death.get(v, end+1) for v in operands):
        return None
    left, right = zip(*pairs)
    return left, right, cut


@dataclass
class Threshold:
    certificate: Certificate
    # Ordered from least to most significant. Each pair identifies (wire, write time).
    shared: tuple
    first_key: tuple
    second_key: tuple
    cuts: tuple


def analyze(circuit, output):
    gates = normalize(circuit, output, 0)
    end = len(gates)
    while end and gates[end-1] == ('X', output):
        end -= 1
    if not end or gates[end-1][0] != 'CX' or gates[end-1][-1] != output:
        return None
    other = gates[end-1][1]
    fair = set()
    start = 0
    while start < end-1 and gates[start][0] == 'H':
        wire = gates[start][1]
        if wire in fair:
            return None
        fair.add(wire)
        start += 1
    if not fair or output in fair or other in fair:
        return None
    writes = defaultdict(list)
    current, definitions, death = {}, {}, {}
    for time in range(start+1, end):
        name, *qs = gates[time-1]
        target = qs[-1]
        if name == 'H' or (target in fair and any(q not in fair for q in qs[:-1])):
            return None
        old = current.get(target, (target, 0))
        node = target, time
        definitions[node] = (old, *(current.get(q, (q, 0)) for q in qs[:-1]))
        death[old] = time
        writes[target].append(node)
        current[target] = node
    first = _comparison(output, writes, definitions, fair, death, end)
    second = _comparison(other, writes, definitions, fair, death, end)
    if first is None or second is None:
        return None
    if first[0] == second[0]:
        shared, key1, key2 = first[0], first[1], second[1]
    elif first[1] == second[1]:
        shared, key1, key2 = first[1], first[0], second[0]
    else:
        return None
    common_top = 0
    for a, b in zip(reversed(key1), reversed(key2)):
        if a != b:
            break
        common_top += 1
    limit = Fraction(0) if common_top == len(shared) else Fraction(1, 2 << common_top)
    lower, upper = (1-limit, Fraction(1)) if (len(gates)-end) % 2 else (Fraction(0), limit)
    cert = Certificate('comparisons with a shared uniform threshold', lower, upper)
    return Threshold(cert, shared, key1, key2, (first[2], second[2]))
