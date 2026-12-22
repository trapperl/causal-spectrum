"""R56: promised decisions on unwrapped data wires. See run() for frozen sampling.

Run OPENBLAS_NUM_THREADS=1 python -u cancellation_geometry_v56.py.
The reference simulator is confined to benchmark selection and validation.
"""
from collections import Counter
from fractions import Fraction
import json
from random import Random
from time import perf_counter

from bqp_experiment_v5 import bitlist, random_circuit, reference
from cancellation_geometry_v13 import ordered_tree
from cancellation_geometry_v15 import search
from cancellation_geometry_v16 import checkpoint, quadratic_gap
from cancellation_geometry_v17 import compact
from cancellation_geometry_v50 import core, make_plan, contract, prepare, verdict

LOW = Fraction(1, 3)
HIGH = Fraction(2, 3)
LIMIT = 20_000_000


def interval(center, low, high, den):
    a, b = sorted(center + Fraction(x, den) for x in (low, high))
    return max(0, a), min(1, b)


def correction_route(f, v, den):
    start = perf_counter()
    center, tasks = prepare(f, v, den, 8)
    low = sum(t[2] for t in tasks)
    high = sum(t[3] for t in tasks)
    prepared = perf_counter()-start
    used = charged = 0
    first = None
    for done in range(len(tasks)+1):
        a, b = interval(center, low, high, den)
        assert a <= b
        label = verdict(a, b)
        if label and first is None:
            first = dict(label=label, interval=[a,b], tasks=done, entries=used,
                         seconds=perf_counter()-start)
        if done == len(tasks):
            assert a == b
            break
        _, _, lo, hi, scale, phase, plan = tasks[done]
        if charged + plan.entries > LIMIT:
            break
        value, _, work = contract(phase, plan)
        value *= scale
        assert lo <= value <= hi
        low += value-lo
        high += value-hi
        used += work
        charged += plan.entries
    return dict(first=first, final_interval=[a,b], finished=(done==len(tasks)),
                total_tasks=len(tasks), completed=done, entries=used,
                prepare_seconds=prepared, seconds=perf_counter()-start)


def solve(gates):
    start = perf_counter()
    f, v, den = checkpoint(gates, 0)
    order = list(bitlist(v))
    root, _ = ordered_tree(f,order)
    f, v, exponent, *_ = search(f,v,order,steps=2,initial=root)
    f, v, scale = core(f,v)
    den /= Fraction(2)**exponent
    if not scale or not any(m.bit_count()==3 for m in f):
        value = scale*quadratic_gap(f,v) if scale else 0
        p = (1-Fraction(value,den))/2
        return dict(stage='algebraic exact', residual_bits=v.bit_count(),
                    common_seconds=perf_counter()-start, p=p, label=verdict(p,p))
    den /= scale
    f = compact(f,v)
    v = (1<<v.bit_count())-1
    elapsed = perf_counter()-start
    corrections = correction_route(f,v,den)
    start = perf_counter()
    plan = make_plan(f,v,8)
    direct = dict(ceiling=plan.entries)
    if plan.entries <= LIMIT:
        value, _, work = contract(f,plan)
        direct.update(entries=work, p=(1-Fraction(value,den))/2)
    direct['seconds'] = perf_counter()-start
    return dict(stage='cubic', residual_bits=v.bit_count(), common_seconds=elapsed,
                corrections=corrections, direct=direct)


def run():
    for n in (8,10,12):
        selected = Counter()
        screened = Counter()
        for i in range(400):
            seed = 560000+n*1000+i
            gates = [('H', k) for k in range(n)] + random_circuit(n,11*n,Random(seed))
            truth, _ = reference(gates, 0)
            side = 'YES' if truth >= HIGH else 'NO' if truth <= LOW else 'gap'
            screened[side] += 1
            if side == 'gap' or selected[side] == 3:
                continue
            selected[side] += 1
            result = solve(gates)
            if result['stage'] == 'cubic':
                row = result['corrections']
                for bounds in [row['final_interval']] + ([row['first']['interval']] if row['first'] else []):
                    assert bounds[0] <= truth <= bounds[1]
                if row['first']:
                    assert row['first']['label'] == side
                if 'p' in result['direct']:
                    assert result['direct']['p'] == truth
            else:
                assert result['p'] == truth and result['label'] == side
            print(json.dumps(dict(kind='case', data_wires=n, seed=seed,
                                  reference=truth, side=side, **result),default=str),flush=True)
            if selected['YES'] == selected['NO'] == 3:
                break
        print(json.dumps(dict(kind='sampling',data_wires=n,screened=screened,
                              selected=selected)),flush=True)


if __name__=='__main__':
    run()
