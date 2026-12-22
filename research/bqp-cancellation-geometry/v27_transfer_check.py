"""Independent signed transfer check of the clean Round 27 benchmark references."""
from cancellation_geometry_v25 import dense_links
from cancellation_geometry_v6 import exact_from_residues


def clean_transfer(phase, blocks):
    """Read local constraints and every surviving nearest-neighbor edge from H."""
    weights = {0: 1}
    remaining = set(phase)
    for index in range(blocks):
        offset = 8 * index
        sites = 63 << offset
        pivots = [64 << offset, 128 << offset]
        constraints = []
        for pivot in pivots:
            terms = {m for m in remaining if m & pivot}
            remaining.difference_update(terms)
            equation = [m ^ pivot for m in terms]
            assert all(m & ~sites == 0 for m in equation)
            constraints.append(equation)
        feasible = []
        for local in range(64):
            a = local << offset
            if all(sum(a & m == m for m in eq) % 2 == 0 for eq in constraints):
                feasible.append(a)
        assert len(feasible) == 10
        edge = 0
        if index:
            previous_sites = sites >> 8
            edges = {m for m in remaining if m & previous_sites and m & sites}
            assert len(edges) == 1
            edge = edges.pop()
            assert edge.bit_count() == 2
            remaining.remove(edge)
        weights = {
            a: 4 * sum(-v if edge and (a | b) & edge == edge else v
                       for b, v in weights.items())
            for a in feasible
        }
    assert not remaining
    return sum(weights.values())


if __name__ == '__main__':
    for blocks in (8, 12):
        seed = 25100 + blocks
        _, clean, variables, _ = dense_links(blocks, seed)
        result = clean_transfer(clean, blocks)
        reference, _, _ = exact_from_residues(clean, variables, max_width=16)
        assert result == reference
        print(f'n={8*blocks} seed={seed} transfer={result} crt={reference} match=True')
