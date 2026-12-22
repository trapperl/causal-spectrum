"""Fresh matched-order comparison and exhaustive checks of the cut objective."""
import argparse
from fractions import Fraction
import json
from random import Random

from bqp_experiment_v5 import random_circuit
from cancellation_geometry_v70_checks import truth
from cancellation_geometry_v72_checks import checked, timed
from cancellation_geometry_v73 import decide as serial, score_changes
from cancellation_geometry_v73_checks import cases, reorder
from cancellation_geometry_v74 import cut_plan, decide, dependency_order, interior


def selftest():
    rng = Random(740)
    for _ in range(120):
        g = random_circuit(5,rng.randrange(3,11),rng)
        prefix, suffix, score = cut_plan(g)
        parents, _ = dependency_order(g)
        weights = score_changes(g)[1:]
        best = 0
        for mask in range(1 << len(g)):
            chosen = {i for i in range(len(g)) if mask & (1 << i)}
            if all(parents[i] <= chosen for i in chosen):
                best = max(best,sum(weights[i] for i in chosen))
        assert best == score
        shuffled = reorder(g,rng)
        assert (prefix,suffix,score) == cut_plan(shuffled)
        o, a = rng.randrange(5),rng.randrange(32)
        p = truth(g,o,a)
        assert truth(prefix+suffix,o,a) == p
        cert = interior(g,o,a)
        assert cert.lower <= p <= cert.upper


def run():
    originals = {}
    for k,(key,n,kind,form,g,o,a) in enumerate(cases('cg74-blind-v1',(18,))):
        plan = cut_plan(g)
        if form != 'original':
            assert plan == originals[key][0]
        methods = [('serial',serial),('dependency',decide)]
        results = {name: timed(fn,g,o,a) for name,fn in (methods if k%2==0 else methods[::-1])}
        probe = timed(interior,g,o,a)
        p = truth(g,o,a)
        if form == 'original':
            originals[key] = (plan,p)
        else:
            assert originals[key][1] == p
        actual = 'NO' if p<=Fraction(1,3) else 'YES' if p>=Fraction(2,3) else 'GAP'
        for result in [*results.values(),probe]:
            checked(result,p,actual)
        print(json.dumps(dict(key=key,kind=kind,form=form,actual=actual,truth=p,
                              cut=len(plan[0]),suffix=len(plan[1]),score=plan[2],
                              **results,probe=probe),default=str),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--selftest',action='store_true')
    if parser.parse_args().selftest:
        selftest()
    else:
        run()
