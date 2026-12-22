"""Finite check for marked_cell.md. Run from this directory with Python 3.10+.

Use the project's strip wiring and two-choice equations. No full q**4 board
is materialized. This is a proof check for one input bit, not a solver.
"""
from collections import Counter
from itertools import product
from sudoku import sparse_strip, strip_decision


def check(table):
    # Four input flags, one per word (u,v). Exactly the off-diagonal words
    # activate the marked cell. P(u) determines which of + or - is selected.
    clauses = [('plus', 'minus', 'neutral'), ('F', 'F', 'T'),
               ('u', '~u', 'F'), ('v', '~v', 'F'),
               ('00', '01', 'u'), ('10', '11', '~u'), ('01', '11', '~v'),
               ('00', '11', 'active'), ('active', 'neutral', 'F')]
    for out, bit in [('plus', 1), ('minus', 0)]:
        flags = [flag if table[i] == bit else 'F' for i, flag in enumerate(('01', '10'))]
        clauses += [(*flags, '~'+out), (out, '~'+out, 'F')]
    for key in ('u', 'v'):
        for j in '01':
            for gate in (key, '~'+key):
                clauses.append((gate, gate+j+'a', gate+j+'b'))

    graph, names = sparse_strip.compile_triples(clauses)
    groups = list(strip_decision.strip_groups(graph.palette, graph.palette, graph.color))
    labels, rules = strip_decision.contract(groups)
    source = {name: (*edge, 1) for name, edge in zip(names, graph.source, strict=True)}
    inverse = {abs(labels[pos]): (name, labels[pos] > 0) for name, pos in source.items()}
    assert len(inverse) == len(names) == len(set(map(abs, labels.values())))
    # After binary contraction only copies of the original triples remain.
    def lit(pos):
        name, sign = inverse[abs(pos)]
        assert sign == (pos > 0)
        return name
    assert {tuple(sorted(map(lit, row))) for row in rules} == {
        tuple(sorted(row)) for row in clauses}

    masks = {}
    all_grids = []
    for u, v in product(range(2), repeat=2):
        base = {'F': 0, 'T': 1, 'u': u, 'v': v, 'active': u ^ v,
                'neutral': int(u == v), 'plus': (u ^ v) * table[u],
                'minus': (u ^ v) * (1-table[u])}
        for x in ('u', 'v', 'plus', 'minus'):
            base['~'+x] = 1 - base[x]
        for word in ('00','01','10','11'):
            base[word] = int(word == str(u)+str(v))
        grids = set()
        for choices in product(range(2), repeat=4):
            bits = dict(base)
            for i, key in enumerate(('u', 'v')):
                for j in '01':
                    choice = choices[2*i+int(j)]
                    for gate in (key, '~'+key):
                        bits[gate+j+'a'] = (1-bits[gate])*choice
                        bits[gate+j+'b'] = (1-bits[gate])*(1-choice)
            assert all(sum(bits[x] for x in row) == 1 for row in clauses)
            def selected(label):
                name, sign = inverse[abs(label)]
                return bool(bits[name]) == (sign == (label > 0))
            grid = frozenset(p for p, label in labels.items() if selected(label))
            assert all(sum(p in grid for p in row) == 1 for row in groups)
            grids.add(grid)
        assert len(grids) == 16
        all_grids.extend(grids)
        mask = frozenset.union(*grids)
        assert all(sum(p in mask for p in row) <= 2 for row in groups)
        assert {c for i, j, c in mask if (i,j) == (0,1)} == {
            0 if u == v else 1 if table[u] else 2}
        masks[u, v] = mask
    assert len(set(all_grids)) == 64

    # Enumerate every possible family of size at least 16 up to containment.
    # A three-way group forces an omission in any admissible subfamily.
    seen, best = set(), set()
    def visit(subset):
        if len(subset) < 16 or subset in seen:
            return
        seen.add(subset)
        support = frozenset.union(*subset)
        for row in groups:
            if len(row) == 3 and all(p in support for p in row):
                for p in row:
                    visit(frozenset(g for g in subset if p not in g))
                return
        assert len(subset) == 16
        best.add(support)
    visit(frozenset(all_grids))
    assert best == set(masks.values())

    c = len(masks[0,0])
    def score(mask):
        return len(mask) + sum(source[key] in mask for key in ('u','v'))
    assert all(score(mask) == c+u+v for (u,v),mask in masks.items())
    assert Counter(score(mask)-c for mask in best) == {0: 1, 1: 2, 2: 1}
    false_plus = (*source['plus'][:2], 0)
    shifted = min(score(mask)+2*(false_plus in mask) for mask in best)
    assert shifted-c == (1 if any(table) else 2)
    assert sum(source['plus'] in mask for mask in best) == sum(table)
    print('P =', table, 'grids = 64, maxima = 4, base =', c, 'shifted minimum =', shifted)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled.')
    for truth_table in product(range(2), repeat=2):
        check(truth_table)
