"""Fair-seed circuits for testing gate-wise averaging and its limits."""
from bqp_experiment_v5 import normalize


def modulo_circuit(n, flip=False, delayed_parity=False, scramble=True):
    """Test weight = 0 mod 3, optionally with an additional gated even-parity test."""
    if type(n) is not int or n < 1:
        raise ValueError('require at least one bit')
    gates = [('H', i) for i in range(n)]
    if scramble and n >= 3:
        for i in range(n):
            gates.append(('CCX', i, (i+1)%n, (i+2)%n))
    u, v, flag, out = range(n, n+4)
    for i in range(n):
        gates += [('CCX', i, v, u), ('CCX', i, u, v), ('CX', i, u)]
    gates += [('X', u), ('X', v), ('CCX', u, v, flag)]
    if delayed_parity:
        gates.append(('CX', flag, out))
        gates.extend(('CCX', flag, i, out) for i in range(n))
    else:
        out = flag
    if flip:
        gates.append(('X', out))
    return gates, out


def full_denominator(circuit, output):
    """Keep the promise and force an odd accepting count over all fresh fair seeds."""
    gates = normalize(circuit, output, 0)
    seeds = []
    for gate in gates:
        if gate[0] != 'H':
            break
        seeds.append(gate[1])
    classical = gates[len(seeds):]
    if len(set(seeds)) != len(seeds) or any(g[0] == 'H' for g in classical):
        raise ValueError('expected distinct initial Hadamards then reversible basis gates')
    trial_bits = max(1, len(seeds))
    n = 3*trial_bits + 1
    result = [('H', i) for i in range(n)]
    # Save the all-zero input predicate before the trials modify any inputs.
    result.extend(('X', i) for i in range(n))
    next_site = n
    all_zero = 0
    for i in range(1, n):
        result.append(('CCX', all_zero, i, next_site))
        all_zero = next_site
        next_site += 1
    result.extend(('X', i) for i in range(n))
    old_sites = sorted({output} | {q for g in classical for q in g[1:]})
    answers = []
    for j in range(3):
        sites = {q:j*trial_bits+k for k, q in enumerate(seeds)}
        for q in old_sites:
            if q not in sites:
                sites[q] = next_site
                next_site += 1
        result.extend((g[0], *(sites[q] for q in g[1:])) for g in classical)
        answers.append(sites[output])
    a, b, c = answers
    result.extend(('CCX', u, v, next_site) for u, v in ((a,b), (b,c), (a,c)))
    result.append(('CX', all_zero, next_site))
    return result, next_site


def delayed_products(n, flip=False):
    """Intersect a modulo-three flag with the even parity of a second pass of products."""
    from random import Random

    if type(n) is not int or n < 4 or n % 2:
        raise ValueError('require an even number of at least four bits')
    gates, flag = modulo_circuit(n, scramble=False)
    rng = Random(n+113)
    gates[n:n] = [('CCX', *rng.sample(range(n), 3)) for _ in range(4*n)]
    q, out = flag+1, flag+2
    gates.extend(('CCX', i, i+n//2, q) for i in range(n//2))
    gates += [('X', q), ('CCX', flag, q, out)]
    if flip:
        gates.append(('X', out))
    return gates, out
