"""Shorten a coherent phase bank when its measured tag parity has a classical derivative."""
from bqp_experiment_v5 import bitlist, cone, normalize, toggle
from cancellation_geometry_v16 import derivative


def _tag_layer(gates, end, tags):
    start = end-len(tags)
    return start >= 0 and {gate for gate in gates[start:end]} == {('H', t) for t in tags}


def _shorten(gates, output):
    end = len(gates)
    corrections = []
    while end and gates[end-1][-1] == output and gates[end-1][0] in ('CCX', 'X'):
        corrections.append(gates[end-1][1:-1])
        end -= 1
    tags = set()
    while end and gates[end-1][0] == 'CX' and gates[end-1][-1] == output:
        t = gates[end-1][1]
        if t in tags:
            return None
        tags.add(t)
        end -= 1
    if not tags or any(tags.intersection(term) for term in corrections):
        return None
    if not _tag_layer(gates, end, tags):
        return None
    end -= len(tags)

    bank = []
    while end >= 3:
        left, diagonal, right = gates[end-3:end]
        if (diagonal[0] not in ('X', 'CX', 'CCX') or output in diagonal[1:]
                or left != right or right != ('H', diagonal[-1])):
            break
        bank.append(diagonal[1:])
        end -= 3
    if not bank or not _tag_layer(gates, end, tags):
        return None
    prefix = gates[:end-len(tags)]
    sites = sorted(tags.union(*bank, *corrections))
    axes = {q:1 << i for i,q in enumerate(sites)}
    phase = set()
    for wires in bank:
        toggle(phase, sum(axes[q] for q in wires))
    shift = sum(axes[t] for t in tags)
    change = set(derivative(phase, shift))
    if any(term & shift for term in change):
        return None

    for wires in corrections:
        toggle(change, sum(axes[q] for q in wires))
    written = {gate[-1] for gate in prefix}
    for t in tags & written:
        toggle(change, axes[t])
    for term in sorted(change):
        controls = [sites[axis.bit_length()-1] for axis in bitlist(term)]
        prefix.append((('X', 'CX', 'CCX')[len(controls)], *controls, output))
    candidate = cone(prefix, output)
    return candidate if len(candidate) < len(gates) else None


def reduce_tail(circuit, output):
    """Return an output-equivalent shorter gate list on zero input, or None."""
    gates = normalize(circuit, output, 0)
    changed = False
    while True:
        shorter = _shorten(gates, output)
        if shorter is None:
            return gates if changed else None
        gates = shorter
        changed = True
