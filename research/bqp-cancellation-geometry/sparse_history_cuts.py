"""Search all reachable computational-basis cuts for a signed-history contraction."""
from collections import defaultdict
from fractions import Fraction

from bqp_experiment_v5 import bitlist, cone, normalize
from cancellation_geometry_v69 import Certificate
from input_diagonal_groups import compile_observable, history_sum, polynomial
from outcome_overlap import evolve
from transported_charge import compact_gates


def overlap(observable, state, budget):
    """Contract a real sparse ket with W† Z W, including off-diagonal terms."""
    gates, phase, x_forms, z_forms = observable
    active = sum(1 << wire for wire, form in x_forms.items() if form)
    pairs = defaultdict(int)
    labels = sorted(state)
    for i, right in enumerate(labels):
        sign_form = 0
        for bit in bitlist(right):
            sign_form ^= z_forms.get(bit.bit_length() - 1, 0)
        for j in range(i, len(labels)):
            left = labels[j]
            displacement = left ^ right
            if displacement & ~active:
                continue
            # Symmetry gives the other half of the real observable matrix.
            weight = state[left] * state[right] * (1 if i == j else 2)
            key = displacement, sign_form & ~1
            pairs[key] += -weight if sign_form & 1 else weight

    total = Fraction(0)
    for (displacement, form), weight in pairs.items():
        if weight:
            terminal = [value ^ ((displacement >> wire) & 1)
                        for wire, value in x_forms.items()]
            entry = history_sum(gates, phase ^ polynomial(form), terminal, budget)[0]
            if entry is None:
                return None
            total += weight * entry
    return (1 - total / sum(a*a for a in state.values())) / 2


def certificate(circuit, output, budget):
    if type(budget) is not int or budget < 1:
        raise ValueError('positive history and state budget required')
    physical = cone(normalize(circuit, output, 0), output)
    sites = sorted({output} | {q for gate in physical for q in gate[1:]})
    gates = compact_gates(physical, sites)
    out = sites.index(output)
    states = [{0: 1}]
    for name, *wires in gates:
        operation = name, 1 << wires[-1], sum(1 << q for q in wires[:-1])
        following = evolve(states[-1], operation)
        if len(following) > budget:
            break
        states.append(following)
    else:
        state = states[-1]
        accepted = sum(a*a for label, a in state.items() if (label >> out) & 1)
        probability = Fraction(accepted, sum(a*a for a in state.values()))
        return Certificate('exact sparse forward state', probability, probability, cut=len(gates))

    for cut in reversed(range(len(states))):
        observable = compile_observable(gates[cut:], out)
        probability = overlap(observable, states[cut], budget)
        if probability is not None:
            return Certificate('sparse prefix and signed suffix histories',
                               probability, probability, cut=cut)
    return None
