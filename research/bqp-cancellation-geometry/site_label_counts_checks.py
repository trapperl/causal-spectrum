"""Test gate-discovered label counts, with direct calculations independent of discovery."""
from fractions import Fraction
from itertools import combinations, product
from math import prod
from random import Random

from bqp_experiment_v5 import reference
from combined_coverage_checks import exact_probability, graph
from paired_disagreement_families import coupled, phase_return
from paired_disagreements import analyze as paired, compile_paths
from shared_value_messages import decide
from site_label_counts import Factors, certificate, local_factors, signed_sum


def literal_sum(model):
    sites = list(model.weights)
    total = 0
    for labels in product(range(4), repeat=len(sites)):
        x = dict(zip(sites, labels))
        term = prod(w[x[i]] for i,w in model.weights.items())
        total += term*prod(k[x[i]][x[j]] for (i,j),k in model.edges.items())
    return total*model.scalar


def table_checks():
    rng = Random(326)
    for _ in range(40):
        n = rng.randrange(1,7)
        row = tuple(rng.randrange(-2,3) for _ in range(4))
        weights = {i:row if i%2 else row[::-1] for i in range(n)}
        edge = tuple(tuple(rng.randrange(-2,3) for _ in range(4)) for _ in range(4))
        edges = {(i,j):edge for i,j in combinations(range(n),2) if rng.randrange(3)}
        model = Factors(weights, edges, rng.choice((-1,1)))
        wanted = literal_sum(model)
        assert signed_sum(model, model.classes()) == wanted
        model.eliminate()
        assert signed_sum(model, model.classes()) == wanted


def gate_checks():
    rng = Random(32)
    for _ in range(70):
        width = rng.randrange(2,7)
        terms = [t for d in (2,3) for t in combinations(range(width),d) if rng.randrange(5)==0]
        gates,out = phase_return(width,terms,rng.choice((1,2)),rng.choice((True,False)))
        p = reference(gates,out)[0]
        result = certificate(gates,out,1 << 18)
        if result is not None:
            assert result.lower == result.upper == p
        actual = decide(gates,out)
        assert actual.lower <= p <= actual.upper


def changed_graph(r, mode, flip=False):
    m, edges = graph(r)
    if mode == 'two types':
        edges = [(a,b) for a,b in edges if b >= r or (a < r//2) == (b < r//2)]
    if mode == 'cycle':
        edges = [(a,b) for a,b in edges if b >= r or b-a not in (1,r-1)]
    terms = [(3*i,3*i+1,3*i+2) for i in range(m)]
    terms.extend((3*a,3*b) for a,b in edges)
    if mode == 'linked triples':
        terms.extend((3*i,3*i+3,3*i+6) for i in range(r-2))
    return phase_return(3*m, terms, 2, flip)


def family_checks():
    for r in (3,6,12,21):
        m, edges = graph(r)
        for flip in (False,True):
            shuffled = edges.copy()
            Random(r).shuffle(shuffled)
            gates,out = coupled(m,shuffled,flip=flip)
            # Wire renaming and phase word ordering provide no site or type names.
            renamed = {q:3*(2*3*m-q)+17 for g in gates for q in g[1:]}
            gates = [(name,*(renamed[q] for q in qs)) for name,*qs in gates]
            cert = decide(gates,renamed[out])
            target = exact_probability(r)
            assert cert.method == 'exact interchangeable site-label counts'
            assert cert.lower == cert.upper == (1-target if flip else target)
    for mode in ('two types','cycle','linked triples'):
        r = 8 if mode != 'linked triples' else 6
        gates,out = changed_graph(r,mode)
        model = local_factors(compile_paths(gates,out))
        if mode == 'linked triples':
            assert model is None
            for flip in (False,True):
                gates,out = changed_graph(r,mode,flip)
                cert = decide(gates,out)
                assert cert.label == ('YES' if flip else 'NO')
                extra = paired(gates,out).certificate
                assert (extra.lower,extra.upper) == (0,1)
            continue
        model.eliminate()
        groups = model.classes()
        assert sorted(map(len,groups)) == ([4,4] if mode=='two types' else [1]*r)
        assert signed_sum(model,groups) == literal_sum(model)
        cert = certificate(gates,out,2000)
        if mode == 'two types':
            assert cert.method == 'exact interchangeable site-label counts'
        else:
            assert cert.method == 'absolute local site-weight bound' and cert.upper < Fraction(1,3)
    print('Checked exact, two-type, asymmetric, and joint-abstention families.')


if __name__ == '__main__':
    table_checks()
    gate_checks()
    family_checks()
