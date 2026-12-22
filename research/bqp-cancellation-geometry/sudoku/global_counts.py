"""Infer cardinality bounds across several switches, then use them as resources."""
from collections import Counter, defaultdict
from itertools import combinations
from fractions import Fraction
from math import gcd
from typing import NamedTuple

from . import capacity, global_cover, global_weights, guarded_choices, reserve, substitutions, tight
from .arithmetic import Inconsistent, propagate
from .squares import canonical


def prepare(equations):
    reduced,mapping = tight.contract(equations)
    return reduced,mapping,canonical(capacity.join_chains(reduced))


def offers(rows,*,ignore_slack=False):
    """Orient simple rows on the sole signed literal shared with other long rows."""
    candidates = {i:g for i,g in enumerate(rows)
                  if len(g)>=4 and len(set(map(abs,g)))==len(g)}
    if ignore_slack:
        # An equation with its own unused alternative may describe a capacity.
        # It still participates in conflicts and propagation.
        degree = Counter(abs(x) for g in rows for x in g)
        candidates = {i:g for i,g in candidates.items() if all(degree[abs(x)]>1 for x in g)}
    freq = Counter(x for g in candidates.values() for x in g)
    out = defaultdict(list)
    for i,g in candidates.items():
        shared = [x for x in g if freq[x]>1]
        if len(shared)==1:
            off, = shared
            out[-off].append((i,tuple(x for x in g if x!=off)))
    return out


def parts(graph):
    unseen = set(graph)
    for seed in sorted(graph):
        if seed not in unseen:
            continue
        unseen.remove(seed)
        queue = [seed]
        for x in queue:
            more = graph[x]&unseen
            unseen -= more
            queue.extend(sorted(more))
        yield sorted(queue)


def conflicts(rows,terms):
    graph = {x:set() for x in terms}
    for g in rows:
        present = set(g)&terms
        for x in present:
            graph[x].update(present-{x})
    for x in terms:
        if -x in terms:
            graph[x].add(-x)
    return graph


def local_caps(requests,graph):
    owner = {x:i for items in requests.values() for i,opts in items for x in opts}
    cross = {x:{y for y in graph[x] if owner[y]!=owner[x]} for x in graph}
    for group in parts(cross):
        if all(len(cross[x])==len(group)-1 for x in group):
            yield group
        else:
            # A connected component need not be a clique.
            for x in group:
                yield [x]


def limit(weights,space):
    """At most this many switches fit, even if the cheapest ones go first."""
    for n,cost in enumerate(sorted(weights)):
        if space<cost:
            return n
        space -= cost
    return len(weights)


class Law(NamedTuple):
    weights: dict
    space: int
    cap: int


def combine(rows,demands,parents,mode):
    """Sum parent inequalities, charge each row its minimum, and round exactly."""
    if isinstance(mode,dict) and set(mode) in ({'scores'},{'axes','boxes'},{'reserve','cores'}):
        options = []
        terms = set()
        activation = set()
        for i,a in demands:
            if (type(i)!=int or not 0<=i<len(rows) or type(a)!=int or
                    -a not in rows[i] or len(set(rows[i]))!=len(rows[i])):
                raise ValueError('invalid scored request')
            activation.add(a)
            opts = set(rows[i])-{-a}
            if not opts or opts&terms:
                raise ValueError('overlapping requests')
            options.append(opts)
            terms.update(opts)
        if len(activation)!=1:
            raise ValueError('need a common activation')
        if 'reserve' in mode:
            reserve.verify(options,parents,mode)
        elif 'scores' in mode:
            global_weights.verify(options,parents,mode['scores'])
        else:
            global_cover.verify(options,parents,mode)
        return Law(dict.fromkeys(activation,1),0,0)
    scaled = isinstance(mode,list) and len(mode)==2 and all(type(v)==int for v in mode)
    if scaled:
        num,den = mode
        if not 0<num<den:
            raise ValueError('invalid scale')
    if not demands or not scaled and mode not in ('weight','count','rank'):
        raise ValueError('invalid summation')
    selected = []
    counted = set()
    for i,a in demands:
        if type(i)!=int or not 0<=i<len(rows) or type(a)!=int or not a:
            raise ValueError('unknown request')
        row = rows[i]
        if -a not in row or len(set(map(abs,row)))!=len(row):
            raise ValueError('invalid request')
        opts = set(row)-{-a}
        if not opts or counted&opts:
            raise ValueError('empty row or repeated option')
        counted.update(opts)
        selected.append((a,opts))
    cost = Counter()
    space = 0
    for p in parents:
        if scaled:
            cost.update({x:num*w//den for x,w in p.weights.items()})
            space += num*p.space//den
        elif mode=='weight':
            cost.update(p.weights)
            space += p.space
        elif mode=='rank':
            subset = counted.intersection(p.weights)
            cost.update(subset)
            space += limit([p.weights[x] for x in subset],p.space)
        else:
            cost.update(p.weights.keys())
            space += p.cap
    if not counted.issubset(cost):
        raise ValueError('missing resource')
    demand = Counter()
    for a,opts in selected:
        demand[a] += min(cost[x] for x in opts)
    if min(demand.values())<=0:
        raise ValueError('empty charge')
    scale = gcd(*demand.values())
    weights = {x:w//scale for x,w in demand.items()}
    return Law(weights,space//scale,limit(list(weights.values()),space//scale))


def shortage(items,source,laws,ranked):
    """Recover a deficient subset for one activation, allowing spare capacity elsewhere."""
    supply = sorted({source[x] for _,opts in items for x in opts})
    slots = {}
    size = 0
    for j in supply:
        slots[j] = range(size,size+laws[j].cap)
        size += laws[j].cap
    def destinations(x):
        j = source[x]
        # In descending cost order, the kth chosen item costs at most space/k.
        return slots[j][:laws[j].space//laws[j].weights[x]] if ranked else slots[j]
    adj = [{v for x in opts for v in destinations(x)} for _,opts in items]
    core = tight.matching_core(adj,size)
    if core and len({v for i in core for v in adj[i]})<len(core):
        return [items[i] for i in sorted(core)]


def multiplier(requests,parents):
    """Check the breakpoints where a row's minimum charge can increase.

    The discovery algorithm assigns each option to just one parent.
    Only the sum for one activation is tested here.
    """
    weights = {x:w for p in parents for x,w in p.weights.items()}
    charges = Counter(min(weights[x] for x in opts) for _,opts in requests)
    sizes = Counter(p.space for p in parents)
    # Bound the number of breakpoints even for very large integer coefficients.
    candidates = {Fraction(j,c) for c in charges for j in range(1,min(c,len(requests)+1))}
    for rate in sorted(candidates):
        a,b = rate.numerator,rate.denominator
        def total(bag):
            return sum(k*(a*w//b) for w,k in bag.items())
        if total(charges)>total(sizes):
            return [a,b]


def discover(rows,*,weighted=True,ranked=True,scaling=True,score_steps=64,cover=True,reserves=True):
    """Rows must be canonical. Proof steps refer only to rows and earlier bounds."""
    todo = offers(rows)
    if reserves:
        other = offers(rows,ignore_slack=True)
        if sum(map(len,other.values()))>sum(map(len,todo.values())):
            todo = other
    leaves = {x for items in todo.values() for _,opts in items for x in opts}-set(todo)
    graph = conflicts(rows,leaves)
    source,steps,laws = {},[],[]
    ranked = weighted and ranked
    def emit(step,law):
        source.update(dict.fromkeys(law.weights,len(steps)))
        steps.append(step)
        laws.append(law)
    for group in local_caps(todo,graph):
        emit(dict(clique=group),Law(dict.fromkeys(group,1),1,1))
    while todo:
        ready = {a:items for a,items in todo.items()
                 if all(x in source for _,opts in items for x in opts)}
        if not ready:
            break
        uses = defaultdict(set)
        for a,items in ready.items():
            for _,opts in items:
                for x in opts:
                    uses[source[x]].add(a)
        links = {a:set() for a in ready}
        for users in uses.values():
            anchor = min(users)
            links[anchor].update(users)
            for a in users:
                links[a].add(anchor)
        for component in parts(links):
            chosen = {a:todo.pop(a) for a in component}
            def add_bound(items):
                ids = sorted({source[x] for pairs in items.values() for _,opts in pairs for x in opts})
                parents = [laws[j] for j in ids]
                demands = [[i,a] for a,pairs in items.items() for i,_ in pairs]
                modes = ('weight','count') if weighted else ('count',)
                if ranked:
                    modes += ('rank',)
                choices = [(m,combine(rows,demands,parents,m)) for m in modes]
                best,law = min(choices,key=lambda pair:pair[1].cap)
                if law.cap and weighted and scaling and len(items)==1:
                    rate = multiplier(next(iter(items.values())),parents)
                    if rate:
                        best = rate
                        law = combine(rows,demands,parents,best)
                if law.cap and weighted and score_steps and len(items)==1:
                    options = [opts for _,opts in next(iter(items.values()))]
                    scores = global_weights.discover(options,parents,score_steps)
                    if scores:
                        best = dict(scores=scores)
                        law = combine(rows,demands,parents,best)
                if law.cap and weighted and cover and len(items)==1:
                    options = [opts for _,opts in next(iter(items.values()))]
                    proof = global_cover.discover(options,parents)
                    if proof:
                        best = proof
                        law = combine(rows,demands,parents,best)
                if law.cap and weighted and reserves and len(items)==1:
                    options = [opts for _,opts in next(iter(items.values()))]
                    proof = reserve.discover(options,parents)
                    if proof:
                        best = proof
                        law = combine(rows,demands,parents,best)
                emit(dict(demands=demands,using=ids,mode=best,cap=law.cap),law)
            # A smaller subsystem may already refute one of the switches.
            for a,items in list(chosen.items()):
                sub = shortage(items,source,laws,ranked)
                if sub:
                    add_bound({a:sub})
                    del chosen[a]
            if chosen:
                add_bound(chosen)
    if reserves and weighted:
        requests = offers(rows)
        steps.extend(substitutions.discover(rows,requests))
        for step,result,_ in guarded_choices.discover(rows,requests):
            if result['status']=='impossible':
                steps.append(step)
    return steps


def replay(rows,steps):
    """Validate the counting implications without repeating orientation or matching."""
    known = {x for g in rows for x in g}
    terms = {x for s in steps for x in s.get('clique',())}
    if not terms<=known:
        raise ValueError('unknown literal')
    graph = conflicts(rows,terms)
    bounds = []
    for step in steps:
        if 'substitution' in step:
            substitutions.verify(rows,step)
            bounds.append(Law({step['active']:1},0,0))
            continue
        if 'guard' in step:
            guarded_choices.verify(rows,step)
            bounds.append(Law({step['guard']:1},0,0))
            continue
        if 'clique' in step:
            group = step['clique']
            if (set(step)!={'clique'} or not group or any(type(x)!=int for x in group)
                    or len(set(group))!=len(group)
                    or any(y not in graph[x] for x,y in combinations(group,2))):
                raise ValueError('unproved mutual exclusion')
            bounds.append(Law(dict.fromkeys(group,1),1,1))
            continue
        if set(step)!={'demands','using','cap','mode'}:
            raise ValueError('invalid summation record')
        ids = step['using']
        if any(type(j)!=int or not 0<=j<len(bounds) for j in ids):
            raise ValueError('unknown resource')
        law = combine(rows,step['demands'],[bounds[j] for j in ids],step['mode'])
        if type(step['cap'])!=int or step['cap']!=law.cap:
            raise ValueError('incorrect bound')
        bounds.append(law)
    return bounds


def deductions(equations):
    reduced,mapping,rows = prepare(equations)
    steps = discover(rows)
    bounds = replay(rows,steps)
    fixed = {}
    for terms,_,cap in bounds:
        if cap:
            continue
        for x in terms:
            if fixed.setdefault(abs(x),int(x<0))!=int(x<0):
                raise Inconsistent('opposing capacity deductions')
    if fixed:
        propagate(rows,fixed)
        propagate(reduced,fixed)
    out = {x:int(fixed[abs(y)]==(y>0)) for x,y in mapping.items() if abs(y) in fixed}
    return out,dict(enumerate(rows)),steps
