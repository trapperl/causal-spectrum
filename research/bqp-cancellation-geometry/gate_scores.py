"""Gate-only path selection. Recipes and closed scalar contractions, no state vectors."""
from collections import defaultdict
from fractions import Fraction as F
from heapq import heappush, heappop

from bqp_experiment_v5 import BudgetExceeded, normalize
from influence_space import compile_actions, dot, inverse, mv, verdict
from path_selection import interval
from projection_rounds import fit_path


def gap2(x, y):
    """A rational lower bound on (sqrt(x)-sqrt(y))^2 within a factor two."""
    return (x-y)**2/(2*(x+y)) if x+y else F(0)


def select(G, H, ids, fit, *, prefer_words=True):
    """Use only existing compression data. Requires positive fitted defect."""
    path = fit['path']
    m, r = len(ids), len(G)
    inv = inverse(G)
    leaks = []
    for A in H:
        cols = [mv(inv,col) for col in A]
        leaks.append([[a-dot(row,col) for a,col in zip(row,cols)] for row in A])

    def part(op, c):
        u = mv(leaks[op],c)
        return dot(c,u),op,c,u

    best = F(-1)
    for i,op in enumerate(ids,1):
        z = path[i]
        left = part(op,[(m-1)*a-m*b for a,b in zip(z,path[i-1])])
        right = (part(ids[i],[m*(a-b) for a,b in zip(z,path[i+1])])
                 if i<m else (F(0),None,None,None))
        a,b = (left,right) if left[0]>=right[0] else (right,left)
        val = gap2(a[0],b[0])
        if val>best:
            best, large, small, time = val,a,b[0],i
    if not best or best < fit['objective']/(4*m*m):
        raise ArithmeticError("length gap below theorem")
    big,op,c,u = large
    L = leaks[op]
    # Prefer an existing column as parent if it already has enough alignment.
    word = None
    if prefer_words:
        for j in range(r):
            if L[j][j]:
                aligned = u[j]**2/L[j][j]
                if aligned > small and gap2(aligned,small) >= best/4:
                    word = j
                    break
    if word is not None:
        weights = tuple(F(i==word) for i in range(r))
    else:
        # Cap per-column denominator growth. All retained columns have norm <= 8m^2.
        scale = 1 << (1024*r*m**3).bit_length()
        while F(8*r*m*m,scale)**2 > best/64:
            scale *= 2
        weights = tuple(F(round(t*scale),scale) for t in c)
    outside = dot(weights,mv(L,weights))
    if outside <= 0:
        raise ArithmeticError("dependent selection")
    aligned = dot(weights,u)**2/outside
    score = gap2(aligned,small) if aligned>small else F(0)
    if score < best/4:
        raise ArithmeticError("lost separation")
    return dict(op=op,weights=weights,step=time,large=big,small=small,
                score=score,drop=score/(1+4*m),word=word)


class Network:
    """Binary factors. Nonnegative integers name variables. -1 and -2 mean 0 and 1."""
    def __init__(self, reader):
        self.reader = reader
        self.count = self.serial = self.power = 0
        self.scalar = 1
        self.buckets = defaultdict(set)
        self.tables = {}
        self.wires = defaultdict(lambda:((),(0,)))
        self.sides = {}

    def new(self):
        self.count += 1
        return self.count-1

    def add(self,scope,values):
        if not scope:
            self.scalar *= values[0]
            return
        k = self.serial
        self.serial += 1
        self.tables[k] = (scope,values)
        for q in scope:
            self.buckets[q].add(k)

    def local(self,args,fn):
        scope = tuple(dict.fromkeys(x for x in args if x>=0))
        vals = tuple(fn(*(i>>scope.index(x)&1 if x>=0 else -1-x for x in args))
                     for i in range(1<<len(scope)))
        self.add(scope,vals)

    def compose(self,args,fn):
        # Wire value as a small Boolean function of live path bits.
        scope = tuple(sorted(set().union(*(s for s,_ in args))))
        maps = []
        for s,table in args:
            ix = [0]
            for t in scope:
                step = 1<<s.index(t) if t in s else 0
                ix += [i+step for i in ix]
            maps.append([table[j] for j in ix])
        vals = tuple(fn(*values) for values in zip(*maps))
        for i in reversed(range(len(scope))):
            bit = 1<<i
            if all(vals[j]==vals[j^bit] for j in range(len(vals)) if j&bit):
                vals = tuple(x for j,x in enumerate(vals) if not j&bit)
                scope = scope[:i]+scope[i+1:]
        return scope,vals

    def bit(self,v):
        return ((v,),(0,1)) if v>=0 else ((),(-1-v,))

    def gate(self,g):
        name,*qs = g
        w = self.wires
        t = qs[-1]
        old = w[t]
        if name=='H':
            self.power += 1
            w[t] = self.bit(self.new())
            self.add(*self.compose([old,w[t]],lambda a,b:1-2*a*b))
        else:
            args = [w[q] for q in qs]
            if sum(len(a) for a,_ in args)>9:
                args = [self.store(a) if len(a[0])>1 else a for a in args]
            new = self.compose(args,lambda *xs:xs[-1]^int(all(xs[:-1])))
            w[t] = self.store(new) if len(new[0])>5 else new

    def store(self,expr):
        out = self.bit(self.new())
        self.add(*self.compose([expr,out],lambda a,b:int(a==b)))
        return out

    def projection(self,op,enabled=-2):
        frame,test,side,bit = self.reader.ops[op]
        for g in frame:
            self.gate(g)
        q = self.wires[test[1]]
        if side is None:
            self.add(*self.compose([q,self.bit(enabled)],lambda a,b:1-a*b))
        else:
            if side not in self.sides:
                self.sides[side] = self.new()
                self.power += 2
            self.add(*self.compose([q,self.bit(enabled),self.bit(self.sides[side])],
                                   lambda a,b,c:1-a*b*int(c==bit)))
        for g in reversed(frame):
            self.gate(g)

    def route(self,top):
        """One unit of binary flow chooses one path in a recipe DAG."""
        pending = defaultdict(list)
        pending[top].append(-2)
        selected = []
        for k in range(top,0,-1):
            if not pending[k]:
                continue
            active,*rest = pending[k]
            for extra in rest:
                out = self.new()
                self.local((active,extra,out),lambda a,b,c:int(a+b==c))
                active = out
            op,weights = self.reader.recipes[k]
            selected.append((op,active))
            arcs = [(j,t) for j,t in enumerate(weights) if t]
            # Inactive stages must cancel the common denominator.
            den = max(t.denominator for j,t in arcs)
            self.power += 2*(den.bit_length()-1)
            self.local((active,),lambda b:1 if b else den)
            for i,(j,t) in enumerate(arcs):
                arc = self.new() if i+1<len(arcs) else active
                if i+1<len(arcs):
                    nxt = self.new()
                    self.local((active,arc,nxt),lambda a,b,c:int(a==b+c))
                    active = nxt
                self.local((arc,),lambda b:int(t*den) if b else 1)
                pending[j].append(arc)
        return selected

    def close(self):
        for v in self.wires.values():
            self.add(*self.compose([v],lambda x:1-x))
        if self.power%2:
            raise ArithmeticError("unpaired H")
        def neighbors(q):
            return set().union(*(self.tables[i][0] for i in self.buckets[q]))
        heap = []
        stamp = {}
        def refresh(q):
            stamp[q] = stamp.get(q,0)+1
            heappush(heap,(len(neighbors(q)),len(self.buckets[q]),q,stamp[q]))
        for q in self.buckets:
            refresh(q)
        # Some gate variables may have completely canceled out.
        self.scalar <<= self.count-len(self.buckets)
        while heap and self.scalar:
            width,degree,q,s = heappop(heap)
            if stamp.get(q)!=s:
                continue
            del stamp[q]
            self.reader.charge(width,degree)
            rem = tuple(sorted(neighbors(q)-{q}))
            factors = []
            for key in list(self.buckets[q]):
                scope,table = self.tables.pop(key)
                for t in scope:
                    self.buckets[t].remove(key)
                indices = [0]
                for t in rem:
                    delta = 1<<scope.index(t) if t in scope else 0
                    indices += [a+delta for a in indices]
                factors.append((table,indices,1<<scope.index(q)))
            vals = []
            for j in range(1<<len(rem)):
                a = b = 1
                for table,indices,bit in factors:
                    ix = indices[j]
                    a *= table[ix]
                    b *= table[ix+bit]
                    if not (a or b):
                        break
                vals.append(a+b)
            self.add(rem,tuple(vals))
            for t in rem:
                refresh(t)
        return F(self.scalar,1<<(self.power//2))


class Scalars:
    def __init__(self, ops, width_cap=14, work_cap=5000000):
        self.ops = ops
        self.width_cap = width_cap
        self.work_cap = work_cap
        self.queries = self.peak = self.work = 0
        self.recipes = [None]
        self.cache = {}

    def charge(self,width,degree):
        self.peak = max(self.peak,width)
        if width > self.width_cap:
            raise BudgetExceeded("width cap")
        cost = degree << width
        if self.work+cost > self.work_cap:
            raise BudgetExceeded("work cap")
        self.work += cost

    def read(self,left,ops,right):
        """Read <b_left, P_first ... P_last b_right>, with ops in matrix order."""
        # Single-parent words can be flattened and neighboring copies collapsed.
        while left:
            op,c = self.recipes[left]
            if c.count(1)!=1 or sum(bool(x) for x in c)!=1:
                break
            left,ops = c.index(1),(op,)+ops
        while right:
            op,c = self.recipes[right]
            if c.count(1)!=1 or sum(bool(x) for x in c)!=1:
                break
            right,ops = c.index(1),ops+(op,)
        middle = tuple(op for i,op in enumerate(ops) if not i or op!=ops[i-1])
        key = min((left,middle,right),(right,middle[::-1],left))
        if key not in self.cache:
            self.queries += 1
            net = Network(self)
            for op,enabled in reversed(net.route(right)):
                net.projection(op,enabled)
            for op in reversed(middle):
                net.projection(op)
            for op,enabled in net.route(left):
                net.projection(op,enabled)
            self.cache[key] = net.close()
        return self.cache[key]


def exact_score(reader,G,H,ids,fit,op,weights):
    """Optional audit of the normalized extension. Never needed for selection."""
    L = H[op]
    u = mv(L,weights)
    outside = dot(weights,u)-dot(u,mv(inverse(G),u))
    if outside <= 0:
        raise ValueError('no new direction')
    def apply(j,c):
        return sum((x*y*reader.read(a,(op,j),b)
                    for a,x in enumerate(weights) if x for b,y in enumerate(c) if y),F(0))
    score = F(0)
    path = fit['path']
    m = len(ids)
    for i,j in enumerate(ids,1):
        z = path[i]
        s = dot(u,z)+apply(j,[(m-1)*a-m*b for a,b in zip(z,path[i-1])])
        if i<m:
            s += m*apply(ids[i],[a-b for a,b in zip(z,path[i+1])])
        score += s*s
    return score/outside


def solve(circuit,output=0,*,rank_cap=8,width_cap=14,work_cap=5000000,
          early=True,prefer_words=True,audit=False):
    if any(type(t)!=int or t<1 for t in (rank_cap,width_cap,work_cap)):
        raise ValueError("positive caps required")
    mode,flip,_,_,ops,ids = compile_actions(normalize(circuit,output,0),output)
    out = dict(lower=F(0),upper=F(1),label='UNRESOLVED',rank=0,history=[],
               reason='rank cap',queries=0,work=0,peak=0)
    if mode!='masked':
        return dict(out,reason='requires projection chain')
    m = len(ids)
    if not m:
        return dict(out,reason='constant',lower=F(flip),upper=F(flip),label=verdict(flip,flip))
    reader = Scalars(ops,width_cap,work_cap)
    out.update(actions=m,unique=len(ops))
    G,H = [],[[] for _ in ops]
    try:
        for k in range(rank_cap):
            for A,mid in [(G,())]+[(A,(j,)) for j,A in enumerate(H)]:
                if k and not mid:
                    last,c = reader.recipes[k]
                    row = mv(H[last],c)
                    row.append(dot(c,row))
                elif k and mid==(last,):
                    row = G[-1][:]
                else:
                    row = [reader.read(i,mid,k) for i in range(k+1)]
                for old,x in zip(A,row):
                    old.append(x)
                A.append(row)
            fit = fit_path(G,[H[i] for i in ids])
            j = fit['objective']
            if k:
                prev = out['history'][-1]
                if j > prev['objective']-prev['drop']:
                    raise ArithmeticError("contracted path violated descent")
            a,b = interval(fit,m)
            if flip:
                a,b = -b,-a
            lo,hi = max(out['lower'],(1-b)/2),min(out['upper'],(1-a)/2)
            if lo>hi:
                raise ArithmeticError("inconsistent intervals")
            entry = dict(objective=j,lower=lo,upper=hi,queries=reader.queries)
            out['history'].append(entry)
            out.update(rank=k+1,lower=lo,upper=hi,label=verdict(lo,hi))
            if not j or (early and out['label']!='UNRESOLVED'):
                out['reason'] = 'exact path' if not j else 'promise'
                break
            if k+1==rank_cap:
                break
            choice = select(G,H,ids,fit,prefer_words=prefer_words)
            entry.update(choice)
            if audit:
                actual = exact_score(reader,G,H,ids,fit,choice['op'],choice['weights'])
                if actual < choice['score']:
                    raise ArithmeticError("score certificate failed")
                entry['actual'] = actual
            reader.recipes.append((choice['op'],choice['weights']))
    except BudgetExceeded as exc:
        out['reason'] = str(exc)
    out.update(queries=reader.queries,work=reader.work,peak=reader.peak)
    return out
