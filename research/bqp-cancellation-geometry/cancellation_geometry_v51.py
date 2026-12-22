"""R51: discover a direct sum of cubic tensors and price the full Boolean phase."""
from fractions import Fraction
from itertools import combinations
import json
from random import Random
from time import perf_counter

from bqp_experiment_v5 import binary_kernel, normalize, reference
from cancellation_geometry_v9 import gap
from cancellation_geometry_v17 import batch_values, compact, insert, packed_tensor, rows
from cancellation_geometry_v42 import Unsupported
from cancellation_geometry_v45 import monomial_oracle, predicate
from cancellation_geometry_v46 import random_chart
from cancellation_geometry_v48 import archive
from cancellation_geometry_v50 import Plan, adjacency, bags, contract, core, make_plan, verify_plan


def basis(vectors):
    pivots = {}
    return [v for v in vectors if insert(pivots,v)]


def apply(columns, vector):
    result = 0
    while vector:
        bit = vector & -vector
        result ^= columns[bit.bit_length()-1]
        vector ^= bit
    return result


def center_blocks(phase,n):
    tensor = packed_tensor(phase,n)
    if len(basis(tensor)) != n:
        raise Unsupported("cubic tensor has a radical")
    # Matrix A is packed column first. For each alternating slice M, impose
    # A^t M = M A. Alternation makes these conditions symmetric in the slots.
    def equations():
        for matrix in tensor:
            rr = rows(matrix,n)
            for i,j in combinations(range(n),2):
                yield (rr[j] << (n*i)) ^ (rr[i] << (n*j))
    center = list(binary_kernel(equations(), (1 << (n*n))-1))
    # On this commutative algebra over GF(2), A -> A^2 + A is linear.
    # Track dependencies among the images to get the Boolean idempotents.
    pivots = {}
    projections = []
    for mat in center:
        columns = rows(mat,n)
        key = mat ^ sum(apply(columns,col) << (n*i) for i,col in enumerate(columns))
        witness = mat
        while key:
            p = key.bit_length()-1
            if p not in pivots:
                pivots[p] = key,witness
                break
            k,w = pivots[p]
            key ^= k
            witness ^= w
        else:
            projector = rows(witness,n)
            assert all(apply(projector,c)==c for c in projector)
            projections.append(projector)
    parts = [[1<<i for i in range(n)]]
    for proj in projections:
        new = []
        for block in parts:
            images = [apply(proj,v) for v in block]
            for side in (images, [v^a for v,a in zip(block,images)]):
                group = basis(side)
                if group:
                    new.append(group)
        parts = new
    assert sum(map(len,parts))==n and len(basis(v for block in parts for v in block))==n
    return parts,len(center)


def rewrite(f,columns):
    """Interpolate the complete cubic ANF after x = columns*z, including lower degrees."""
    n = len(columns)
    masks = [sum(1<<i for i in idx) for d in range(4) for idx in combinations(range(n),d)]
    values = batch_values(f,[apply(columns,m) for m in masks],n)
    packed = values.to_bytes((len(masks)+7)//8,'little')
    out = set()
    for j,m in enumerate(masks):
        val = (packed[j//8]>>(j%8))&1
        sub = m
        while sub:
            sub = (sub-1)&m
            val ^= sub in out
        if val:
            out.add(m)
    return out


def forest_plan(f,blocks,cap):
    """Eliminate complete leaf blocks before their unique remaining neighbor."""
    neighbors = [set() for _ in blocks]
    owner = [i for i,block in enumerate(blocks) for _ in block]
    for term in f:
        touch = {owner[i] for i in range(term.bit_length()) if (term>>i)&1}
        if len(touch)>1 and term.bit_count()==3:
            raise AssertionError("mixed cubic term in the discovered chart")
        if len(touch)==2:
            a,b = touch
            neighbors[a].add(b)
            neighbors[b].add(a)
    edges = sum(map(len,neighbors))//2
    remaining = set(range(len(blocks)))
    starts = [sum(map(len,blocks[:j])) for j in range(len(blocks))]
    order = []
    while remaining:
        leaf = next((j for j in sorted(remaining) if len(neighbors[j]&remaining)<=1),None)
        if leaf is None:
            return None,edges
        remaining.remove(leaf)
        order.extend(1<<i for i in range(starts[leaf],starts[leaf]+len(blocks[leaf])))
    n = len(owner)
    scopes = bags(f,(1<<n)-1,order)
    width = max((b.bit_count() for b in scopes),default=0)
    if width>cap:
        return None,edges
    plan = Plan(0,tuple(order),width,sum(1<<b.bit_count() for b in scopes))
    verify_plan(f,(1<<n)-1,plan,cap)
    return plan,edges


def recover(f,n,cap=8):
    if any(t<0 or t.bit_length()>n or t.bit_count()>3 for t in f):
        raise Unsupported("phase must be cubic or lower on the data wires")
    parts,dimension = center_blocks(f,n)
    columns = [v for block in parts for v in block]
    transformed = rewrite(f,columns) if len(parts)>1 else set(f)
    plan,edges = forest_plan(transformed,parts,cap)
    if plan is None:
        plan = make_plan(transformed,(1<<n)-1,cap)
    return transformed,plan,dict(center_dimension=dimension,block_sizes=list(map(len,parts)),
                                 cross_edges=edges,columns=columns)


def readout(data,aux):
    # Clean ancillas, arbitrary data wires. Return one iff all data bits are zero.
    gates = [('X',w) for w in data]
    gates.append(('CCX',data[0],data[1],aux))
    for j,w in enumerate(data[2:],1):
        gates.append(('CCX',aux+j-1,w,aux+j))
    return gates,aux+len(data)-2


def fourier_circuit(n,phase,flip=False):
    hs = [('H',i) for i in range(n)]
    oracle = monomial_oracle(n,sorted(phase))
    tail,out = readout(list(range(n)),n+2)
    return (hs+oracle+[('H',n),('X',n),('H',n)]+oracle[::-1]+hs+tail+
            ([('X',out)] if flip else [])),out


def circuit_phase(circuit,out):
    gates = normalize(circuit,out,0)
    for pos,g in enumerate(gates[:-2]):
        if g[0]!='H' or gates[pos+1:pos+3]!=[('X',g[1]),g]:
            continue
        n = next((i for i in range(pos) if gates[i][0]!='H'),pos)
        data = [h[1] for h in gates[:n]]
        if n<2 or len(set(data))!=n:
            continue
        oracle = gates[n:pos]
        if any(x[0]=='H' for x in oracle):
            continue
        end = pos+3+len(oracle)
        if gates[pos+3:end]!=oracle[::-1] or gates[end:end+n]!=gates[:n]:
            continue
        tail = gates[end+n:]
        if len(tail)<=n:
            continue
        aux = tail[n][-1]
        if any(aux+j in data for j in range(n-1)):
            continue
        expected,output = readout(data,aux)
        if output==out and tail in (expected,expected+[('X',out)]):
            return n,predicate(data,oracle,g[1]), len(tail)!=len(expected)
    raise Unsupported("expected a clean phase oracle and an all-zero Fourier readout")


def solve(circuit,out):
    n,f,flip = circuit_phase(circuit,out)
    h,plan,info = recover(f,n)
    signed,_,entries = contract(h,plan)
    p0 = Fraction(signed,1<<n)**2
    return 1-p0 if flip else p0,plan,info,entries


def checks():
    for m in (2,3,4,6,8,10):
        n = 3*m
        live = (1<<n)-1
        original = {7<<(3*j) for j in range(m)}
        # Link consecutive triples via quadratic terms so a product of block
        # probabilities is incorrect. The graph of block couplings is a path.
        original.update((1<<(3*j+2))|(1<<(3*j+3)) for j in range(m-1))
        truth,_,_ = contract(original,make_plan(original,live,8))
        assert truth == 2*4**m - 2**m
        for trial in range(2):
            chart,_ = random_chart(n,Random(51000+100*m+trial))
            columns = [sum(((chart[i]>>j)&1)<<i for i in range(n)) for j in range(n)]
            hidden = rewrite(original,columns)
            gates,out = fourier_circuit(n,hidden,trial==1)
            direct = make_plan(hidden,live,8)
            clique = all(ns.bit_count()==n-1 for ns in adjacency(hidden,live).values())
            start = perf_counter()
            p,plan,info,actual = solve(gates,out)
            elapsed = perf_counter()-start
            p0 = Fraction(truth,1<<n)**2
            assert p==(1-p0 if trial else p0)
            assert info['block_sizes']==[3]*m and info['cross_edges']==m-1
            assert plan.leaves==1 and plan.width<=6
            if n<=9:
                assert reference(gates,out)[0]==p
            print(json.dumps(dict(kind='hidden_path',n=n,trial=trial,gates=len(gates),p=str(p),
                                  raw_leaves=direct.leaves,raw_clique=clique,discovered_leaves=plan.leaves,
                                  width=plan.width,entries=actual,seconds=round(elapsed,4),**info)),
                  flush=True)
    # The same cubic tensor with dense cross-block quadratic couplings.
    n = 18
    dense = {7 << i for i in range(0,n,3)}
    dense.update((1<<(3*a+t))|(1<<(3*b+t))
                 for a,b in combinations(range(n//3),2) for t in range(3))
    chart,_ = random_chart(n,Random(51181))
    scrambled = rewrite(dense,chart)
    h,plan,info = recover(scrambled,n)
    signed,_,_ = contract(h,plan)
    expected,_,_ = contract(dense,make_plan(dense,(1<<n)-1,8))
    assert signed==expected and info['cross_edges']==15 and info['block_sizes']==[3]*6
    print(json.dumps(dict(kind='dense_coupling',n=n,discovered_leaves=plan.leaves,
                          entry_bound=plan.entries,**info)),flush=True)

    rng = Random(51100)
    passed = declined = 0
    for n in range(5,10):
        for _ in range(8):
            f = {t for t in range(1<<n) if t.bit_count()<=3 and rng.randrange(4)==0}
            try:
                h,plan,_ = recover(f,n)
            except Unsupported:
                declined += 1
                continue
            assert contract(h,plan)[0]==gap(f,(1<<n)-1)
            passed += 1
    controls = [fourier_circuit(6,{7,56,15}),fourier_circuit(6,{7})]
    g,out = fourier_circuit(6,{7,56})
    controls.append((g[:-1],out))
    for g,out in controls:
        try:
            solve(g,out)
        except Unsupported:
            continue
        raise AssertionError("unsupported circuit returned an answer")
    print(json.dumps(dict(kind='validation',random_accepted=passed,random_declined=declined,
                          intentional_rejections=len(controls))),flush=True)
    for seed,f,v,den,gates,out in archive():
        h,w,scale = core(f,v)
        n = w.bit_count()
        h = compact(h,w)
        live = (1<<n)-1
        raw = make_plan(h,live,8)
        start = perf_counter()
        if not any(term.bit_count()==3 for term in h):
            assert (1-Fraction(contract(h,raw)[0]*scale,den))/2==reference(gates,out)[0]
            print(json.dumps(dict(kind='archive',seed=seed,core_bits=n,status='quadratic after R21',
                                  raw_leaves=raw.leaves)),flush=True)
            continue
        rec,plan,info = recover(h,n)
        elapsed = perf_counter()-start
        # Verify all polynomial coefficients after reversing the basis change.
        columns = info['columns']
        aug = [(sum(((c>>i)&1)<<j for j,c in enumerate(columns)) | (1<<(n+i)))
               for i in range(n)]
        for j in range(n):
            pivot = next(i for i in range(j,n) if aug[i]>>j&1)
            aug[j],aug[pivot] = aug[pivot],aug[j]
            for i in range(n):
                if i!=j and aug[i]>>j&1:
                    aug[i] ^= aug[j]
        inverse = [sum(((r>>(n+j))&1)<<i for i,r in enumerate(aug)) for j in range(n)]
        assert rewrite(rec,inverse)==h
        selected = 'recovered' if plan.entries < raw.entries else 'raw'
        value,_,_ = contract(rec,plan) if selected=='recovered' else contract(h,raw)
        assert (1-Fraction(value*scale,den))/2==reference(gates,out)[0]
        print(json.dumps(dict(kind='archive',seed=seed,core_bits=n,raw_leaves=raw.leaves,
                              discovered_leaves=plan.leaves,raw_entry_bound=raw.entries,
                              recovered_entry_bound=plan.entries,selected=selected,
                              recovery_seconds=round(elapsed,4),**info)),flush=True)


if __name__=='__main__':
    checks()
