"""Two switched charge systems on a three-dimensional torus, compiled as Sudoku."""
from itertools import product

from .unique_family import Board, compile_graph


def network(m):
    """Replace each site by a directed triangle with one external axis per port."""
    if type(m) is not int or m < 2:
        raise ValueError('side must be an integer at least two')
    stars = [[] for _ in range(3*m**3)]
    edges = []

    def join(a, b):
        stars[a].append((len(edges), 1))
        stars[b].append((len(edges), -1))
        edges.append((a, b))

    for xyz in product(range(m), repeat=3):
        site = sum(t*m**i for i, t in enumerate(xyz))
        for j in range(3):
            u = 3*site+j
            join(u, 3*site+(j+1)%3)
            step = 1 if xyz[j] < m-1 else 1-m
            join(u, u+3*step*m**j)
    return edges, stars


def instance(m):
    edges, stars = network(m)
    # 0 means off, 1 selects binary charges, 2 selects ternary charges.
    values = [True, False, False]
    clauses = [[0, 1, 2]]

    def fresh(bit):
        values.append(bit)
        return len(values)-1

    for q in (2, 3):
        opposite = [[fresh(True) for _ in range(q)] for _ in edges]
        for v, star in enumerate(stars):
            dummy = fresh(True)
            clauses.append([dummy, q-1])
            legal = [(a, fresh(False)) for a in product(range(q), repeat=4)
                     if sum(t*s for t, (_, s) in zip(a, star)) % q == (v == 0)]
            clauses.append([dummy]+[x for a, x in legal])
            for i, (edge, _) in enumerate(star):
                for c in range(q):
                    clauses.append([opposite[edge][c]]+[x for a, x in legal if a[i] == c])
    return clauses, values


def puzzle(m):
    graph = compile_graph(*instance(m))
    board = Board(graph)
    flags = tuple(board.source_cell(graph, j) for j in range(3))
    return board, flags
