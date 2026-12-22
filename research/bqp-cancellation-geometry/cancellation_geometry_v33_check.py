"""Check recovered affine domains against original cubic truth tables."""
from random import Random
from cancellation_geometry_v17 import rows
from cancellation_geometry_v29_stream import compile_stream
from cancellation_geometry_v29_zero import linear_support
from cancellation_geometry_v30_check import oracle
from cancellation_geometry_v33 import flip_domain


def test():
    rng = Random(33005)
    tried = recovered = 0
    for d in range(1,5):
        for k in range(5):
            terms = [m for m in range(1 << (d+k)) if m.bit_count() <= 3
                     and (m & ((1<<d)-1)).bit_count() <= 2]
            for _ in range(10):
                phase = [m for m in terms if rng.randrange(4)==0]
                plan = compile_stream(phase,d+k,[1<<i for i in range(d)])
                valid,_ = oracle(phase,plan)
                matrices = [rows(m,d) for m in (plan.initial_matrix,*plan.matrix_deltas)]
                support = linear_support(plan)
                for h in range(k+1):
                    for z in range(1,1<<d):
                        tried += 1
                        space = flip_domain(plan,h,z,matrices,support)
                        if space is None:
                            continue
                        recovered += 1
                        origin,basis,eq = space
                        labels = {origin}
                        for v in basis:
                            labels |= {a^v for a in labels}
                        truth = {high for high in range(1<<(k-h))
                                 if all(valid[(high<<h)|low] & (1<<z) for low in range(1<<h))}
                        predicted = {a for a in range(1<<(k-h))
                                     if all((a&m).bit_count()%2==b for m,b in eq)}
                        assert predicted == labels == truth
    print(f'PASS {tried} candidate/width cases, {recovered} returned domains checked exhaustively')


if __name__ == '__main__':
    test()
