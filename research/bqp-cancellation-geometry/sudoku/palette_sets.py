"""Recover sets of colors from conflicts between two sides of complete bipartite graphs."""
from collections import defaultdict
from itertools import combinations
from math import comb

from . import borrow,local_maps,palette_relations,phases


def cover(graph):
    """Close pairs of common neighborhoods. Cover remaining edges with stars."""
    common = defaultdict(set)
    for i,nb in enumerate(graph):
        for pair in combinations(sorted(nb),2):
            common[pair].add(i)
    candidates = set()
    for right in {tuple(sorted(s)) for s in common.values() if len(s)>=2}:
        left = set.intersection(*(graph[x] for x in right))
        candidates.add(tuple(sorted((tuple(sorted(left)),right))))
    remaining = [set(nb) for nb in graph]
    cuts = []
    for a,b in sorted(candidates,key=lambda p:(-len(p[0])*len(p[1]),p)):
        if all(remaining[x].isdisjoint(b) for x in a):
            continue
        cuts.append((a,b))
        for x in a:
            remaining[x].difference_update(b)
        for y in b:
            remaining[y].difference_update(a)
    while any(remaining):
        i = max(range(len(graph)),key=lambda j:len(remaining[j]))
        cuts.append(((i,),tuple(sorted(remaining[i]))))
        for j in remaining[i]:
            remaining[j].remove(i)
        remaining[i].clear()
    return cuts


def orient(cuts):
    """Use one parity bit per cut so every shared row lies on opposite sides."""
    uses = defaultdict(list)
    for i,pair in enumerate(cuts):
        for side,part in enumerate(pair):
            for x in part:
                uses[x].append((i,side))
    links = [[] for _ in cuts]
    for hits in uses.values():
        if len(hits)>2:
            return
        if len(hits)==2:
            (i,a),(j,b) = hits
            links[i].append((j,1^a^b))
            links[j].append((i,1^a^b))
    flips = {}
    for root in range(len(cuts)):
        if root in flips:
            continue
        flips[root] = 0
        todo = [root]
        for i in todo:
            for j,delta in links[i]:
                bit = flips[i]^delta
                if j not in flips:
                    flips[j] = bit
                    todo.append(j)
                elif flips[j]!=bit:
                    return
    return [(set(pair[flips[i]]),set(pair[1-flips[i]])) for i,pair in enumerate(cuts)]


def directed(cuts):
    """A row on plus i and minus j needs a member of S_i outside S_j."""
    plus = {v:i for i,(a,b) in enumerate(cuts) for v in a}
    arcs = [set() for _ in cuts]
    for j,(a,b) in enumerate(cuts):
        for v in b:
            if v in plus:
                arcs[plus[v]].add(j)
    return arcs


def undirected(arcs,both):
    graph = [set() for _ in arcs]
    for i,nb in enumerate(arcs):
        for j in nb:
            if not both or i in arcs[j]:
                graph[i].add(j)
                graph[j].add(i)
    return graph


def shortage(graph,limit):
    """A found clique certifies shortage. No inference from a failed search."""
    order = sorted(range(len(graph)),key=lambda i:(-len(graph[i]),i))
    for root in order:
        if len(graph[root])<limit:
            break
        chosen = [root]
        for j in order:
            if j in graph[root] and graph[j].issuperset(chosen):
                chosen.append(j)
                if len(chosen)>limit:
                    return chosen


def masks(arcs,k):
    """Construct a set assignment by decreasing ranks or equal-size sets."""
    full = (1<<k)-1
    incoming = [0]*len(arcs)
    for nb in arcs:
        for j in nb:
            incoming[j] += 1
    order = [i for i,x in enumerate(incoming) if not x]
    result = [full-1]*len(arcs)
    for i in order:
        for j in arcs[i]:
            result[j] = min(result[j],result[i]-1)
            incoming[j] -= 1
            if not incoming[j]:
                order.append(j)
    if len(order)==len(arcs) and all(x>0 for x in result):
        return result
    graph = undirected(arcs,False)
    labels = {}
    for i in sorted(range(len(graph)),key=lambda x:(-len(graph[x]),x)):
        used = {labels[j] for j in graph[i] if j in labels}
        labels[i] = next(c for c in range(len(used)+1) if c not in used)
    count = 1+max(labels.values(),default=-1)
    if count>comb(k,k//2):
        return
    return middle(k,[labels[i] for i in range(len(graph))])


def middle(k,colors):
    count = 1+max(colors,default=-1)
    subsets = combinations(range(k),k//2)
    pool = [sum(1<<b for b in next(subsets)) for _ in range(count)]
    return [pool[x] for x in colors]


def lift(graph,cuts,k,sets):
    """Choose one available color per row and validate the resulting coloring."""
    full = (1<<k)-1
    live = [full]*len(graph)
    for (a,b),mask in zip(cuts,sets,strict=True):
        for i in a:
            live[i] &= mask
        for i in b:
            live[i] &= full^mask
    if not all(live):
        raise ArithmeticError('empty palette intersection')
    answer = [(x&-x).bit_length()-1 for x in live]
    phases.verify(graph,k,answer)
    return answer


def reduced_network(graph,k):
    """Materialize only a strictly smaller, bounded-color problem."""
    rows = [tuple(i*k+c for c in range(k)) for i in range(len(graph))]
    return local_maps.network(rows,{x:{j*k+c for j in graph[i]}
                                   for i,r in enumerate(rows) for c,x in enumerate(r)})


def reconstruct(history,colors):
    for old,groups,size in reversed(history):
        colors = lift(old,groups,size,middle(size,colors))
    return colors


def analyze(graph,k):
    """At a reciprocal layer, replace sets by chain indices and repeat."""
    history = []
    levels = []
    while True:
        raw = cover(graph)
        cuts = orient(raw)
        if not cuts or len(cuts)<3:
            break
        arcs = directed(cuts)
        packed = [[sorted(a),sorted(b)] for a,b in cuts]
        width = comb(k,k//2)
        for rule,limit in (('distinct',(1<<k)-2),('incomparable',width)):
            selected = shortage(undirected(arcs,rule=='incomparable'),limit)
            if selected:
                levels.append(dict(rule=rule,cuts=[packed[i] for i in selected]))
                return None,levels
        sets = masks(arcs,k)
        if sets is not None:
            colors = lift(graph,cuts,k,sets)
            return reconstruct(history,colors),None
        if len(cuts)>=len(graph) or width>=len(cuts) or arcs!=undirected(arcs,True):
            break
        levels.append(dict(rule='reduce',cuts=packed))
        history.append((graph,cuts,k))
        graph,k = arcs,width
    if history and k==3:
        rows,bad = reduced_network(graph,k)
        status,choice,proof = borrow.solve(rows,bad,parity=False)
        if status=='unsat':
            levels.append(dict(rule='maps',proof=proof))
            return None,levels
        if status=='sat':
            return reconstruct(history,[x%k for x in choice]),None
    # Reduction can discard useful distinctions. Revisit earlier layers
    # when a smaller necessary problem leaves the answer open.
    for depth in range(len(history),-1,-1):
        if depth<len(history):
            graph,_,k = history[depth]
            raw = cover(graph)
        answer,conflict = palette_relations.analyze(graph,k,raw)
        if answer is not None:
            return reconstruct(history[:depth],answer),None
        if conflict:
            proof = dict(rule='relations',cuts=[[sorted(a),sorted(b)] for a,b in conflict])
            return None,levels[:depth]+[proof]
    return None,None


def discover(rows,bad):
    """Negative records describe the necessary subproblem, positive ones a witness."""
    if not rows or not all(rows):
        return
    choice = [row[0] for row in rows]
    changed = False
    for ids,table,graph,ports in phases.regions(rows,bad):
        colors,levels = analyze(graph,len(table[0]))
        if levels:
            return dict(labels=[[i,list(r)] for i,r in zip(ids,table)],levels=levels)
        if colors is not None:
            for i,r,c in zip(ids,table,colors):
                choice[i] = r[c]
            changed = True
    if changed and borrow.valid(rows,bad,choice):
        return dict(choice=choice)


def replay(rows,bad,record):
    """Check conflicts and set distinctions. No reliance on how the sides were found."""
    if set(record)=={'choice'}:
        choice = tuple(record['choice'])
        if not borrow.valid(rows,bad,choice):
            raise ValueError('invalid assignment')
        return 'sat',choice
    if set(record)!={'levels','labels'} or not record['levels']:
        raise ValueError('invalid palette record')
    seen = set()
    table = []
    for i,order in record['labels']:
        if (type(i)!=int or not 0<=i<len(rows) or i in seen or
                len(order)!=len(rows[i]) or set(order)!=set(rows[i])):
            raise ValueError('invalid alignment')
        if len(order)<3 or table and len(order)!=len(table[0]):
            raise ValueError('inconsistent number of colors')
        seen.add(i)
        table.append(order)
    if not table:
        raise ValueError('missing alignment')
    k = len(table[0])
    n = len(table)
    graph = None
    for depth,level in enumerate(record['levels']):
        if level.get('rule')=='maps':
            if (set(level)!={'rule','proof'} or graph is None or k!=3
                    or depth!=len(record['levels'])-1 or level['proof']['end']!='binary'):
                raise ValueError('invalid terminal map')
            rows2,bad2 = reduced_network(graph,k)
            if borrow.replay(rows2,bad2,level['proof'])[0]!='unsat':
                raise ValueError('no map contradiction')
            return 'unsat',None
        if set(level)!={'rule','cuts'}:
            raise ValueError('invalid proof level')
        cuts = []
        for plus,minus in level['cuts']:
            if not plus or not minus or any(type(x)!=int or not 0<=x<n for side in (plus,minus) for x in side):
                raise ValueError('invalid side')
            a,b = set(plus),set(minus)
            for i in a:
                for j in b:
                    if i==j or (j not in graph[i] if graph is not None else
                                any(y not in bad[x] for x,y in zip(table[i],table[j]))):
                        raise ValueError('unproved disjointness')
            cuts.append((a,b))
        rule = level['rule']
        width = comb(k,k//2)
        if rule=='relations':
            if (len(cuts)<2 or depth!=len(record['levels'])-1 or
                    palette_relations.profiles(cuts,k)):
                raise ValueError('no certified palette contradiction')
            return 'unsat',None
        if rule=='reduce':
            if len(cuts)>=n or width>=len(cuts):
                raise ValueError('invalid reduction size')
            graph = [set() for _ in cuts]
            for i,j in combinations(range(len(cuts)),2):
                a,b = cuts[i]
                c,d = cuts[j]
                if a&d and c&b:
                    graph[i].add(j)
                    graph[j].add(i)
            n,k = len(cuts),width
            continue
        if depth!=len(record['levels'])-1 or rule not in ('distinct','incomparable'):
            raise ValueError('invalid terminal step')
        for (a,b),(c,d) in combinations(cuts,2):
            if not (a&d or c&b) or rule=='incomparable' and not (a&d and c&b):
                raise ValueError('missing distinction')
        if len(cuts)<= (width if rule=='incomparable' else (1<<k)-2):
            raise ValueError('insufficient palettes')
        return 'unsat',None
    raise ValueError('no terminal proof')
