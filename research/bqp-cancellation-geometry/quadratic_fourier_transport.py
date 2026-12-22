"""Pull a quadratic XOR readout through a sequence of coherent phase banks."""
from bqp_experiment_v5 import bitlist, cone, normalize, toggle
from cancellation_geometry_v16 import derivative
from transported_charge import compact_gates


def products(left, right):
    result = set()
    for a in left:
        for b in right:
            toggle(result, a | b)
    return result


def factor(terms):
    """Yield pairs of linear forms, followed by one affine remainder (right=None)."""
    terms = set(terms)
    while True:
        edge = min((m for m in terms if m.bit_count() == 2), default=None)
        if edge is None:
            yield terms, None
            return
        i, j = bitlist(edge)
        left = {m ^ i for m in terms if m.bit_count() == 2 and m & i}
        right = {m ^ j for m in terms if m.bit_count() == 2 and m & j}
        terms ^= products(left, right)
        yield left, right


def read_bank(gates, end, output):
    """Read consecutive H layers enclosing native H/controlled-flip/H phase words."""
    start = end
    while start and gates[start-1][0] == 'H':
        start -= 1
    # The first H of the terminal run closes the last phase word.
    tags = [g[1] for g in gates[start+1:end]]
    tag_set = set(tags)
    if not tags or len(tag_set) != len(tags) or output in tag_set:
        return None
    layer = {('H', t) for t in tags}
    pos = start+1
    phase = set()
    found = None
    while pos >= 3:
        first, mid, last = gates[pos-3:pos]
        if (mid[0] == 'H' or output in mid[1:] or first != last
                or first != ('H', mid[-1])):
            break
        toggle(phase, sum(1 << q for q in mid[1:]))
        pos -= 3
        if pos >= len(tags) and set(gates[pos-len(tags):pos]) == layer:
            found = pos-len(tags), sum(1 << t for t in tags), phase.copy()
    return found


def through_bank(readout, phase, tags, zero):
    """Return the transported quadratic, or None if a parity or degree check fails."""
    result = {m for m in readout if not m & (tags | zero)}
    needed = {m for m in readout if m & tags}
    # Only phase monomials touched by the proposed shift contribute to its derivative.
    incident = {}
    for m in phase:
        for bit in bitlist(m & tags):
            incident.setdefault(bit, set()).add(m)

    def translate(form):
        shift = sum(b for b in form if b & tags)
        affected = set()
        for b in bitlist(shift):
            affected.update(incident.get(b, ()))
        delta = derivative(affected, shift)
        if any(m & tags for m in delta):
            return None
        return {m for m in form ^ delta if not m & zero}

    for left, right in factor(needed):
        a = translate(left)
        if a is None:
            return None
        if right is None:
            result ^= a
        else:
            b = translate(right)
            if b is None:
                return None
            result ^= products(a, b)
    return result if all(m.bit_count() <= 2 for m in result) else None


def reduce_banks(circuit, output):
    """Return a strictly shorter gate list with the same zero-input output probability."""
    raw = normalize(circuit, output, 0)
    sites = sorted({output} | {q for g in raw for q in g[1:]})
    gates = compact_gates(raw, sites)
    out = sites.index(output)
    first_write = {}
    for index, gate in enumerate(gates):
        first_write.setdefault(gate[-1], index)
    end = len(gates)
    readout = set()  # measured wire XOR this polynomial
    best = None
    while end:
        name, *qs = gates[end-1]
        if name == 'H':
            bank = read_bank(gates, end, out)
            if bank is None:
                break
            start, tags, phase = bank
            zero = sum(1 << q for q in range(len(sites)) if first_write.get(q, end) >= start)
            readout = through_bank(readout, phase, tags, zero)
            if readout is None:
                break
            end = start
            # cone pruning is useful even when the synthesized readout is large.
            tail = [(('X', 'CX', 'CCX')[m.bit_count()],
                     *(sites[b.bit_length()-1] for b in bitlist(m)), output)
                    for m in sorted(readout)]
            candidate = cone(raw[:end] + tail, output)
            if len(candidate) < (len(best) if best is not None else len(raw)):
                best = candidate
            continue
        end -= 1
        target = 1 << qs[-1]
        if out in qs[:-1]:
            break
        controls = sum(1 << q for q in qs[:-1])
        if qs[-1] == out:
            toggle(readout, controls)
        else:
            updates = [(m ^ target) | controls for m in readout if m & target]
            for term in updates:
                toggle(readout, term)
        if first_write[qs[-1]] == end and qs[-1] != out:
            readout = {m for m in readout if not m & target}
        if len(qs) == 3 and qs[-1] != out and any(m.bit_count() > 2 for m in readout):
            break
    return best


def compile_fresh_banks(circuit, output):
    """Convert recognized fresh Fourier banks to one fair-seed reversible circuit."""
    raw = normalize(circuit, output, 0)
    sites = sorted({output} | {q for g in raw for q in g[1:]})
    gates = compact_gates(raw, sites)
    first_write = {}
    for i, gate in enumerate(gates):
        first_write.setdefault(gate[-1], i)
    leading = 0
    while leading < len(gates) and gates[leading][0] == 'H':
        leading += 1
    seeds = []
    next_wire = len(sites)
    chunks = []
    end = len(gates)
    changed = False
    while end:
        if end <= leading:
            initial = [g[1] for g in gates[:end]]
            if len(set(initial)) != len(initial):
                return None
            seeds.extend(initial)
            break
        if gates[end-1][0] != 'H':
            chunks.append([gates[end-1]])
            end -= 1
            continue
        bank = read_bank(gates, end, -1)
        if bank is None:
            return None
        start, tags, phase = bank
        if any(first_write[b.bit_length()-1] < start for b in bitlist(tags)):
            return None
        quadratic = set()
        replacement = []
        for m in sorted(phase):
            local = m & tags
            if not local:
                continue
            if local.bit_count() == 1:
                controls = [b.bit_length()-1 for b in bitlist(m ^ local)]
                replacement.append((('X', 'CX', 'CCX')[len(controls)], *controls,
                                    local.bit_length()-1))
            elif local == m and m.bit_count() == 2:
                quadratic.add(m)
            else:
                return None
        for left, right in factor(quadratic):
            if right is None:
                replacement.extend(('X', b.bit_length()-1) for b in sorted(left) if b)
            else:
                for form in (left, right):
                    seeds.append(next_wire)
                    replacement.extend(('CX', next_wire, b.bit_length()-1) for b in sorted(form))
                    next_wire += 1
        chunks.append(replacement)
        end = start
        changed = True
    if not changed:
        return None
    result = [('H', q) for q in seeds]
    for chunk in reversed(chunks):
        result.extend(chunk)
    return result, sites.index(output)
