"""R50. Structure-only cost certificates for the R48 correction subproblems."""
from dataclasses import dataclass, replace
from fractions import Fraction
from random import Random
import json
import sys

from bqp_experiment_v5 import bitlist, decision_polynomial, random_circuit, reference
from cancellation_geometry_v9 import gap
from cancellation_geometry_v21 import reduce_sector
from cancellation_geometry_v22 import restriction_pair
from cancellation_geometry_v34 import integer_gap
from cancellation_geometry_v37_planner import adjacency, elimination_order
from cancellation_geometry_v48 import (archive, candidate_pairs, choose_pair, correction_terms,
                                      prepare_gap, quadratic_gap)


def bags(phase, live, order):
    """Symbolic variable-elimination scopes (no numerical factor tables)."""
    graph = adjacency(phase,live)
    result = []
    for x in order:
        neighbors = graph.pop(x)
        result.append(neighbors|x)
        for b in bitlist(neighbors):
            graph[b] = (graph[b]|neighbors) & ~(b|x)
    assert not graph
    return result


def project(phase, cut):
    # A supergraph of the factors under any values of cut; never XOR scopes.
    return {term & ~cut for term in phase}


@dataclass(frozen=True)
class Plan:
    cut: int
    order: tuple
    width: int
    entries: int

    @property
    def leaves(self):
        return 1 << self.cut.bit_count()


def verify_plan(phase, live, plan, cap):
    if plan.cut & ~live:
        raise ValueError("cut includes an absent variable")
    remaining = live ^ plan.cut
    if sorted(plan.order) != list(bitlist(remaining)):
        raise ValueError("order must cover each unconditioned variable exactly once")
    # Independent verification using factor scopes instead of the fill graph.
    factors = project(phase,plan.cut)
    scopes = []
    for x in plan.order:
        touched = {m for m in factors if m & x}
        bucket = x
        for m in touched:
            bucket |= m
        scopes.append(bucket)
        factors.difference_update(touched)
        factors.add(bucket ^ x)
    width = max((s.bit_count() for s in scopes),default=0)
    entries = plan.leaves * sum(1 << s.bit_count() for s in scopes)
    if width > cap or (width,entries) != (plan.width,plan.entries):
        raise ValueError("scope or entry budget failed verification")


def make_plan(phase,live,cap):
    if cap < 1:
        raise ValueError("expected positive table width")
    cut = 0
    while True:
        remaining = live ^ cut
        scopes = project(phase,cut)
        order,width = elimination_order(scopes,remaining,max_width=remaining.bit_count())
        buckets = bags(scopes,remaining,order)
        oversized = [s for s in buckets if s.bit_count()>cap]
        if not oversized:
            plan = Plan(cut, tuple(order), width,
                        (1<<cut.bit_count()) * sum(1<<s.bit_count() for s in buckets))
            verify_plan(phase,live,plan,cap)
            return plan
        # Cover the greatest total excess among the current oversized bags.
        scores = {}
        for scope in oversized:
            excess = scope.bit_count()-cap
            for bit in bitlist(scope):
                scores[bit] = scores.get(bit,0) + excess
        cut |= max(scores,key=lambda x:(scores[x],-x))


def contract(phase, plan):
    total = entries = leaves = 0
    ones = plan.cut
    while True:
        zeros = plan.cut ^ ones
        sub = set()
        for term in phase:
            if not term & zeros:
                sub.symmetric_difference_update((term & ~plan.cut,))
        value,stats = integer_gap(sub,plan.order)
        total += value
        entries += stats['product_entries']
        leaves += 1
        if not ones:
            break
        ones = (ones-1) & plan.cut
    assert leaves==plan.leaves and entries<=plan.entries
    return total,leaves,entries


def core(phase,live):
    scale = 1
    while any(t.bit_count()==3 for t in phase):
        before = live
        phase,live,mult,_ = reduce_sector(phase,live)
        scale *= mult
        if not scale or live==before:
            break
    return phase,live,scale


def prepare(f,v,den,cap):
    pair = choose_pair(f,v,candidate_pairs(f,v))
    baseline = Fraction(1,2)
    tasks = []
    for j,(phase,live) in enumerate(restriction_pair(f,v,*pair)):
        quadratic = {t for t in phase if t.bit_count()<3}
        baseline -= Fraction(quadratic_gap(quadratic,live),2*den)
        for i,(h,w) in enumerate(correction_terms(phase,live)):
            lo,hi,_ = prepare_gap(h,w,0,cap)
            if lo==hi:
                baseline += Fraction(lo,den)
                continue
            reduced,active,scale = core(h,w)
            plan = make_plan(reduced,active,cap)
            tasks.append((i,j,lo,hi,scale,reduced,plan))
    # Estimated interval gain per symbolic product-table entry.
    tasks.sort(key=lambda z:(-Fraction(z[3]-z[2],max(1,z[-1].entries)),z[0],z[1]))
    return baseline,tasks


def verdict(a,b):
    no = b < Fraction(2,3)
    yes = a > Fraction(1,3)
    if no and yes:
        return "outside promise"
    if no:
        return "NO"
    if yes:
        return "YES"
    return None


def decision_forecast(baseline,tasks,den):
    low,high = sorted(baseline+Fraction(sum(z[k] for z in tasks),den) for k in (2,3))
    width = high-low
    leaves = entries = count = 0
    if verdict(max(0,low),min(1,high)) is None:
        for z in tasks:
            width -= Fraction(z[3]-z[2],abs(den))
            entries += z[-1].entries
            leaves += z[-1].leaves
            count += 1
            if width < Fraction(1,3):
                break
    return dict(completed=count,leaves=leaves,entries=entries,
                remaining_interval_width=width)


def evaluate(baseline,tasks,den,*,exact=False):
    low = sum(z[2] for z in tasks)
    high = sum(z[3] for z in tasks)
    leaves = entries = completed = 0
    while True:
        a,b = sorted((baseline+Fraction(low,den),baseline+Fraction(high,den)))
        a,b = max(0,a),min(1,b)
        assert a<=b
        label = verdict(a,b)
        if completed==len(tasks) or (not exact and label is not None):
            return dict(interval=[a,b],label=label,completed=completed,leaves=leaves,entries=entries)
        _,_,lo,hi,scale,phase,plan = tasks[completed]
        value,count,work = contract(phase,plan)
        value *= scale
        assert lo<=value<=hi
        low += value-lo
        high += value-hi
        leaves += count
        entries += work
        completed += 1


def circuit_plan(gates,output,cap):
    phase,live,hadamards = decision_polynomial(gates,output)
    assert hadamards % 2 == 0
    return phase,make_plan(phase,live,cap),1 << (hadamards//2)


def controls():
    rng = Random(5017)
    leaves = []
    counts = {"NO":0,"YES":0,"outside promise":0}
    for j in range(32):
        n = rng.randint(3,6)
        gates = [('H',i) for i in range(n)] + random_circuit(n,rng.randint(6,22),rng)
        out = j % n
        if j % 2:
            gates.append(('X',out))
        phase,plan,den = circuit_plan(gates,out,8)
        value,used,_ = contract(phase,plan)
        p = (1-Fraction(value,den))/2
        assert p==reference(gates,out)[0]
        counts[verdict(p,p)] += 1
        leaves.append(used)
    print(json.dumps(dict(kind="fresh_circuit_checks",counts=counts,leaf_counts=leaves)))
    deeper = []
    for j in range(12):
        n = 7
        gates = [('H',i) for i in range(n)] + random_circuit(n,70,Random(5020+j))
        gates.append(('CCX',3,5,n))
        if j % 2:
            gates.append(('X',n))
        phase,plan,den = circuit_plan(gates,n,8)
        value,used,actual = contract(phase,plan)
        p = (1-Fraction(value,den))/2
        assert p==reference(gates,n)[0]
        deeper.append(dict(seed=5020+j,leaves=used,forecast=plan.entries,actual=actual,p=str(p)))
    print(json.dumps(dict(kind="deeper_gate_checks",cases=deeper)))
    families = []
    for n in (8,12,16,24,32):
        live = (1<<n)-1
        chain = {7 << i for i in range(n-2)}
        complete = {(1 << i)|(1 << j) for i in range(n) for j in range(i)}
        path_plan = make_plan(chain,live,8)
        dense_plan = make_plan(complete,live,8)
        assert path_plan.leaves==1 and dense_plan.leaves==1 << (n-8)
        families.append(dict(n=n,path_leaves=path_plan.leaves,clique_leaves=dense_plan.leaves))
    print(json.dumps(dict(kind="structural_controls",families=families)))


def checks():
    rng=Random(5001)
    count=0
    for n in range(1,10):
        live=(1<<n)-1
        for _ in range(10):
            terms={t for t in range(1<<n) if t.bit_count()<=3 and rng.randrange(4)==0}
            plan=make_plan(terms,live,rng.randint(2,5))
            assert contract(terms,plan)[0]==gap(terms,live)
            count+=1
    try:
        verify_plan(terms,live,replace(plan,entries=plan.entries-1),5)
    except ValueError:
        pass
    else:
        raise AssertionError("accepted an invalid certificate")
    assert verdict(Fraction(1,3),Fraction(2,3)) is None
    assert verdict(Fraction(1,3),Fraction(1,3))=="NO"
    assert verdict(Fraction(2,3),Fraction(2,3))=="YES"
    print(f"{count} symbolic bounds and exact truth tables checked",file=sys.stderr)


def run():
    for seed,f,v,den,gates,output in archive():
        cap = 8
        base,tasks = prepare(f,v,den,cap)
        direct = make_plan(f,v,cap)
        forecast = dict(roots=len(tasks),leaves=sum(t[-1].leaves for t in tasks),
                        entries=sum(t[-1].entries for t in tasks),
                        cut_sizes=[t[-1].cut.bit_count() for t in tasks])
        print(seed,"forecast",forecast["roots"],forecast["leaves"],forecast["entries"],
              "direct leaves",direct.leaves,file=sys.stderr,flush=True)
        limit = decision_forecast(base,tasks,den)
        decision = evaluate(base,tasks,den)
        assert all(decision[key]<=limit[key] for key in ("completed","leaves","entries"))
        whole = evaluate(base,tasks,den,exact=True)
        truth = reference(gates,output)[0]
        assert decision['interval'][0]<=truth<=decision['interval'][1]
        assert whole['interval']==[truth,truth]
        assert whole['leaves']==forecast['leaves'] and whole['entries']<=forecast['entries']
        signed, count, actual = contract(f,direct)
        assert (1-Fraction(signed,den))/2==truth
        certificates = [dict(correction=i,cell=j,gap_interval=(lo,hi),scale=scale,
                             cut=plan.cut,order=plan.order,width=plan.width,entries=plan.entries)
                        for i,j,lo,hi,scale,_,plan in tasks]
        print(json.dumps(dict(kind="archive",seed=seed,cap=cap,forecast=forecast,
                              normalization=den,baseline=base,certificates=certificates,
                              decision_limit=limit,decision=decision,exact=whole,
                              direct=dict(cut=direct.cut,leaves=count,forecast_entries=direct.entries,
                                          actual_entries=actual),reference=truth),default=str),flush=True)


if __name__=='__main__':
    checks()
    run()
    controls()
