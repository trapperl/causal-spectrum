"""Exact signed sums across one-bit separators of a cubic gate representation."""
from dataclasses import dataclass, field
from fractions import Fraction
from math import prod

from affine_branch_expansion import checked_budget, make_plan
from affine_trace_groups import analyze as affine_traces
from bqp_experiment_v5 import BudgetExceeded, bitlist, decision_polynomial, reference
from cancellation_geometry_v8 import subassignments
from cancellation_geometry_v16 import quadratic_gap
from cancellation_geometry_v42 import Unsupported
from cancellation_geometry_v45 import cover_of
from cancellation_geometry_v69 import Certificate
from fourier_parity_tail import reduce_tail
from fair_seed_interface import reduce_interface
from input_diagonal_groups import certificate as diagonal_history
from joint_pattern import compile_joint, pattern_interval
from live_fair_average import certificate as live_average
from promise_grid import promise_certificate
from quadratic_fourier_transport import compile_fresh_banks, reduce_banks
from residual_summaries import coherent_summary, fair_summary, restricted
from reduced_key import KeyResult, decode as decode_key
from shared_threshold import analyze as threshold_analysis
from output_pattern_evidence import certificate as output_pattern
from sparse_history_cuts import certificate as sparse_history_cuts
from site_label_counts import certificate as site_counts
from transported_charge import compact_gates


def blocks(graph):
    """Iterative depth-first biconnected decomposition, including isolated bits."""
    bags = []
    visited, low, parent = {}, {}, {}
    for root in graph:
        if root in visited:
            continue
        if not graph[root]:
            bags.append(root)
        visited[root] = low[root] = len(visited)
        parent[root] = None
        edges = []
        stack = [(root, iter(bitlist(graph[root])))]
        while stack:
            axis, neighbors = stack[-1]
            other = next(neighbors, None)
            if other is None:
                stack.pop()
                prev = parent[axis]
                if prev is not None:
                    low[prev] = min(low[prev], low[axis])
                    if low[axis] >= visited[prev]:
                        bag = 0
                        while True:
                            edge = edges.pop()
                            bag |= edge
                            if edge == axis | prev:
                                break
                        bags.append(bag)
            elif other not in visited:
                parent[other] = axis
                visited[other] = low[other] = len(visited)
                edges.append(axis | other)
                stack.append((other, iter(bitlist(graph[other]))))
            elif other != parent[axis] and visited[other] < visited[axis]:
                low[axis] = min(low[axis], visited[other])
                edges.append(axis | other)
    return bags


@dataclass
class Block:
    axes: int
    boundary: int = 0
    pins: int = 0
    terms: set = field(default_factory=set)
    children: list = field(default_factory=list)
    parent_bit: int = 0


@dataclass
class Messages:
    bags: list
    order: list
    roots: list

    @property
    def max_pins(self):
        return max((b.pins.bit_count() for b in self.bags), default=0)

    def gap(self, phase):
        tables = {}
        for i in reversed(self.order):
            bag = self.bags[i]
            terms = bag.terms & phase
            table = [0, 0]
            for ones in subassignments(bag.pins):
                weight = prod(tables[child][int(bool(ones & bit))]
                              for bit, child in bag.children)
                if weight:
                    reduced = restricted(terms, bag.pins, ones)
                    weight *= quadratic_gap(reduced, bag.axes ^ bag.pins)
                    table[int(bool(ones & bag.parent_bit))] += weight
            tables[i] = table
        sign = -1 if 0 in phase else 1
        return sign * prod(tables[root][0] for root in self.roots)


def prepare(terms, variables):
    graph = {bit: 0 for bit in bitlist(variables)}
    for term in terms:
        for bit in bitlist(term):
            graph[bit] |= term ^ bit
    bags = [Block(axes) for axes in blocks(graph)]
    owners = {bit: [] for bit in graph}
    for i, bag in enumerate(bags):
        for bit in bitlist(bag.axes):
            owners[bit].append(i)
    for term in terms:
        if term:
            first = term & -term
            i = next(i for i in owners[first] if term & ~bags[i].axes == 0)
            bags[i].terms.add(term)
    for bag in bags:
        bag.boundary = sum(bit for bit in bitlist(bag.axes) if len(owners[bit]) > 1)
        interior_cubics = {term for term in bag.terms if term.bit_count() == 3
                           and not term & bag.boundary}
        bag.pins = bag.boundary | cover_of(interior_cubics, variables.bit_length())

    order, roots, seen, traversed = [], [], set(), set()
    for i in range(len(bags)):
        if i in seen:
            continue
        roots.append(i)
        seen.add(i)
        stack = [i]
        while stack:
            current = stack.pop()
            order.append(current)
            for bit in bitlist(bags[current].boundary):
                if bit in traversed:
                    continue
                traversed.add(bit)
                for child in owners[bit]:
                    if child != current:
                        bags[child].parent_bit = bit
                        bags[current].children.append((bit, child))
                        stack.append(child)
                        seen.add(child)
    return Messages(bags, order, roots)


@dataclass
class Conditioned:
    bit: int
    residual: Messages

    def gap(self, phase):
        return sum(self.residual.gap(restricted(phase, self.bit, value))
                   for value in (0, self.bit))


def discover(support, variables, budget):
    messages = prepare(support, variables)
    if budget is None or 1 << messages.max_pins <= budget:
        return messages
    # A single extra shared value can open a cycle. A common supergraph
    # contains both restrictions, including monomials that cancel in only one.
    for bit in bitlist(variables):
        residual = prepare({term & ~bit for term in support}, variables ^ bit)
        if 1 << residual.max_pins <= budget:
            return Conditioned(bit, residual)
    return None


def fair_model(compiled, budget=None):
    plan = make_plan(compiled)
    h = len(plan.equations)
    n = plan.seeds + h
    constraints = set()
    for j, equation in enumerate(plan.equations):
        multiplier = 1 << (n+j)
        constraints.update(term | multiplier for term in equation)
    support = constraints.union(*plan.guards)
    messages = discover(support, (1 << (n+h))-1, budget)

    def moment(mask):
        phase = constraints.copy()
        for bit in bitlist(mask):
            phase ^= plan.guards[bit.bit_length()-1]
        return Fraction(messages.gap(phase), 1 << n)

    return messages, moment, plan.target


def coherent_tables(circuit, output, budget):
    sites = sorted({output} | {q for gate in circuit for q in gate[1:]})
    phase, variables, hadamards = decision_polynomial(compact_gates(circuit, sites), sites.index(output))
    if any(term.bit_count() == 3 for term in phase):
        messages = discover(phase, variables, budget)
        if messages is None:
            return Certificate('shared-value table exceeds budget', Fraction(0), Fraction(1))
        gap = messages.gap(phase)
    else:
        gap = quadratic_gap(phase, variables)
    assert hadamards % 2 == 0
    p = (1 - Fraction(gap, 1 << (hadamards//2))) / 2
    return Certificate('exact coherent shared-value messages', p, p)


def coherent(circuit, output, budget, inverse_error=4):
    reduced = circuit
    while True:
        shorter = reduce_banks(reduced, output)
        if shorter is None:
            shorter = reduce_tail(reduced, output)
        if shorter is None:
            break
        reduced = shorter
    if reduced is circuit:
        converted = compile_fresh_banks(circuit, output)
        if converted is None:
            return coherent_tables(circuit, output, budget)
        reduced, measured = converted
        method = 'fresh Fourier banks on fair seeds'
    else:
        measured = output
        method = 'Fourier parity tail'
    candidate = solve(reduced, measured, inverse_error, branch_budget=budget)
    if candidate.lower == candidate.upper:
        return Certificate(method, candidate.lower, candidate.upper)
    original = coherent_tables(circuit, output, budget)
    return Certificate(method + ' and coherent tables',
                       max(candidate.lower, original.lower), min(candidate.upper, original.upper))


def _evaluate(circuit, output, inverse_error, branch_budget):
    budget = checked_budget(circuit, inverse_error, branch_budget)
    try:
        compiled = compile_joint(circuit, output)
    except Unsupported:
        original = coherent(circuit, output, budget, inverse_error)
        if original.lower == original.upper:
            return original
        return coherent_summary(circuit, output, budget) or original
    summary = fair_summary(compiled, inverse_error, budget)
    if summary is not None and summary.lower == summary.upper:
        return summary
    messages, moment, target = fair_model(compiled, budget)
    if messages is None:
        original = coherent(circuit, output, budget, inverse_error)
        if original.lower != original.upper:
            original = coherent_summary(circuit, output, budget) or original
    else:
        width = len(compiled.polynomials) - compiled.named_controls
        interval = pattern_interval(width, target, moment, inverse_error)
        lo, hi = interval.lower, interval.upper
        if compiled.flip:
            lo, hi = 1-hi, 1-lo
        original = Certificate('shared-value messages on fair-seed histories', lo, hi)
    if summary is None or (original.lower >= summary.lower and original.upper <= summary.upper):
        return original
    return Certificate('shared-value and residual bounds', max(original.lower,summary.lower),
                       min(original.upper,summary.upper))


def _direct_decide(circuit, output, inverse_error=4, branch_budget=None, *,
           max_block_dimension=7, max_block_bias=Fraction(3,4)):
    """Use promise-only evidence before spending work on the full probability."""
    quick = promise_certificate(circuit, output, inverse_error, branch_budget,
                                max_block_dimension=max_block_dimension, max_block_bias=max_block_bias)
    if quick is not None and quick.label != 'UNRESOLVED':
        return quick
    live_result = live_average(circuit, output, checked_budget(circuit, inverse_error, branch_budget))
    if live_result is not None:
        return live_result
    return _evaluate(circuit, output, inverse_error, branch_budget)


def decide_key(circuit, output, inverse_error=4, branch_budget=None, *,
               max_block_dimension=7, max_block_bias=Fraction(3,4)):
    """Certify the more likely pre-complement key of a verified reduction."""
    wrapper_budget = checked_budget(circuit, inverse_error, branch_budget)
    decoded = decode_key(circuit, output)
    if decoded is None:
        return None
    source, flag = decoded
    budget = checked_budget(source, inverse_error, branch_budget)
    try:
        p, _ = reference(source, flag, max_states=budget)
    except BudgetExceeded:
        cert = decide(source, flag, inverse_error, branch_budget,
                      max_block_dimension=max_block_dimension, max_block_bias=max_block_bias)
    else:
        cert = Certificate('bounded sparse statevector on one source copy', p, p)
    key = KeyResult(cert)
    if key.comparison().label != 'UNRESOLVED':
        return key
    options = dict(max_block_dimension=max_block_dimension, max_block_bias=max_block_bias)
    wrapped = _decide_original(circuit, output, inverse_error, wrapper_budget, options)
    return KeyResult(cert, wrapped)


def decide(circuit, output, inverse_error=4, branch_budget=None, *,
           max_block_dimension=7, max_block_bias=Fraction(3,4)):
    budget = checked_budget(circuit, inverse_error, branch_budget)
    options = dict(max_block_dimension=max_block_dimension, max_block_bias=max_block_bias)
    histogram_budget = (len(circuit)+1)**2 if branch_budget is None else budget
    counted = site_counts(circuit, output, histogram_budget)
    if counted is not None:
        return counted
    original = affine_traces(circuit, output, inverse_error)
    if original is None:
        key = decide_key(circuit, output, inverse_error, branch_budget, **options)
        original = (key.comparison() if key is not None
                    else _decide_original(circuit, output, inverse_error, budget, options))
    if original.label != 'UNRESOLVED':
        return original
    evidence = output_pattern(circuit, output, budget, inverse_error)
    if evidence is not None:
        original = Certificate(evidence.method, max(original.lower,evidence.lower),
                               min(original.upper,evidence.upper))
    if original.label == 'UNRESOLVED':
        exact = diagonal_history(circuit, output, budget)
        if exact is None:
            exact = sparse_history_cuts(circuit, output, budget)
        if exact is not None:
            return exact
    return original


def _decide_original(circuit, output, inverse_error, budget, options):
    threshold = threshold_analysis(circuit, output)
    if threshold is not None:
        return threshold.certificate
    interface = reduce_interface(circuit, output, Fraction(1, 4*inverse_error))
    candidate = None
    if interface is not None:
        candidate = interface.enumerate(output, budget)
        if candidate is None:
            short = _direct_decide(interface.gates, output, inverse_error, budget, **options)
            candidate = interface.bounds(short.lower, short.upper)
        if candidate.label != 'UNRESOLVED':
            return candidate
    original = _direct_decide(circuit, output, inverse_error, budget, **options)
    if candidate is None or (original.lower >= candidate.lower and original.upper <= candidate.upper):
        return original
    return Certificate('uniform interface and original bounds', max(original.lower, candidate.lower),
                       min(original.upper, candidate.upper))


def solve(circuit, output, inverse_error=4, branch_budget=None):
    original = _evaluate(circuit, output, inverse_error, branch_budget)
    if original.label != 'UNRESOLVED':
        return original
    quick = promise_certificate(circuit, output, inverse_error, branch_budget)
    if quick is not None:
        original = Certificate(quick.method, max(original.lower,quick.lower), min(original.upper,quick.upper))
        if original.label != 'UNRESOLVED':
            return original
    live_result = live_average(circuit, output, checked_budget(circuit, inverse_error, branch_budget))
    if live_result is None:
        live_result = affine_traces(circuit, output, inverse_error)
    if live_result is None:
        threshold = threshold_analysis(circuit, output)
        if threshold is None:
            return original
        live_result = threshold.certificate
    return Certificate(live_result.method, max(original.lower, live_result.lower),
                       min(original.upper, live_result.upper))
