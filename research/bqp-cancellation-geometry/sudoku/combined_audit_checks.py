"""Finite stress tests for combined_audit.md. Run from the parent directory
with python -m sudoku.combined_audit_checks. Standard library, Python 3.10+.
"""
from collections import Counter
from itertools import product
from .combined_checks import extend, valid


def owners():
    # Two cliques for XY and XZ with the same two shares of X. The first
    # star in each clique is fully exposed. The residual root is star 3.
    views = [v for v in product(range(2), repeat=5) if valid(v)]
    cases = violations = 0
    for a, b in product(views, repeat=2):
        if a[0] != b[0]:
            continue
        for x, y, z in product(range(2), repeat=3):
            left, right = extend(a, x, y), extend(b, x, z)
            assert left[0] == a and right[0] == b
            assert left[3][0] == right[3][0] == x ^ a[0]
            # This shared value by itself does not certify its owner.
            if not valid(left[3]) and valid(right[3]):
                violations += 1
            # Require only the equations for the observed owners. An
            # unobserved clique can have an incorrect residual equation.
            for take_left, take_right in product(range(2), repeat=2):
                if (take_left and x*y) or (take_right and x*z):
                    continue
                observed = [a, b]
                if take_left:
                    observed.append(left[3])
                    assert left[3][2] == a[4]  # same edge (0,3)
                if take_right:
                    observed.append(right[3])
                    assert right[3][2] == b[4]
                assert all(valid(v) for v in observed)
                cases += 1
    assert violations == 128
    print('Shared values with only the left owner invalid:', violations)
    print('Supported choices after requiring the observed owner equations:', cases)


# A polynomial is a dictionary from sorted tuples of signed symbols to
# coefficients. Positive and negative symbols are independent variables.
def add(p, r, field, scalar=1):
    out = p.copy()
    for term, c in r.items():
        out[term] = (out.get(term, 0) + scalar*c) % field
    return {t: c for t, c in out.items() if c}


def times(p, symbol):
    return {tuple(sorted(t+(symbol,))): c for t, c in p.items()}


def rename(symbol):
    return (1 if symbol > 0 else -1) * (1 if abs(symbol) < 3 else 2)


def image(p, field):
    result = {}
    for t, c in p.items():
        result = add(result, {tuple(sorted(map(rename, t))): c}, field)
    assert len(result) <= len(p)
    return result


def renaming():
    count = duplicates = tautologies = 0
    alphabet = (-3, -2, -1, 1, 2, 3)
    # Duplicate-free, non-tautological source clauses on three variables.
    # The two variables 1 and 2 are identified.
    for field in (2, 3, 5):
        for signs in product((-1, 0, 1), repeat=3):
            orig = tuple(sorted((i+1)*v for i,v in enumerate(signs) if v))
            if not orig:
                continue
            factors = list(map(rename, orig))
            t = tuple(sorted(factors))
            x = next((j for j in factors if -j in factors), None)
            if x is not None:
                tautologies += 1
                # x(x+xbar-1) - (x^2-x) gives x*xbar.
                complement = {(x,): 1, (-x,): 1, (): field-1}
                boolean = {(x,x): 1, (x,): field-1}
                line = add(times(complement, x), boolean, field, -1)
                factors.remove(x)
                factors.remove(-x)
            else:
                duplicates += int(len(set(t)) < len(t))
                line = {tuple(sorted(set(t))): 1}
                for j in set(t):
                    factors.remove(j)
            for j in factors:
                line = times(line, j)
            assert line == {t: 1}
            p = {orig: 1}
            r = {tuple(sorted(-v for v in orig)): 1}
            for j in alphabet:
                premiss = add(p, r, field, j)
                left = image(times(premiss, j), field)
                right = times(add(image(p, field), image(r, field), field, j), rename(j))
                assert left == right
                count += 1
    assert duplicates and tautologies
    print('Clause repairs including duplicate and tautological cases:', duplicates, tautologies)
    print('Renaming and PCR rule identities:', count)


def characters(q):
    # A six-edge star, with incident values signed outwards. Group labels
    # modulo constant shifts, the gradient of a potential at the centre.
    # Check R for every point-indicator, using the phase for charge one.
    # q=2 uses F3; q=3 uses F4 represented by 0,1,t,1+t with t^2=t+1.
    roots = (1, 2) if q == 2 else (1, 2, 3)
    labels = list(product(range(q), repeat=6))
    groups = {}
    for f in labels:
        key = tuple((z-f[0]) % q for z in f)
        groups.setdefault(key, []).append(f)
    assert all(len(orbit)==q for orbit in groups.values())
    killed = retained = 0
    for y in labels:
        ok = sum(y) % q == 1
        for orbit in groups.values():
            total = 0
            for f in orbit:
                exponent = f[0] - sum(a*b for a,b in zip(f, y))
                term = roots[exponent % q]
                total = (total+term) % 3 if q == 2 else total ^ term
            # Fourier coefficients omit the common invertible factor q^-6.
            assert bool(total) == ok
        killed += int(not ok)
        retained += int(ok)
    print('Flow alphabet', q, 'invalid points annihilated:', killed, 'valid retained:', retained)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    owners()
    renaming()
    characters(2)
    characters(3)
