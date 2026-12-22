"""Learn interchangeable patterns from the permitted rows of overlapping tables."""
from collections import defaultdict, Counter
from dataclasses import dataclass
import json
import sys

from .invent_engine import decide
from .partners import filter_pairs
from .sudoku import bitlist


def normalize(sizes,tables):
    sizes = tuple(sizes)
    if any(type(d)!=int or d<1 for d in sizes):
        raise ValueError('positive domain sizes required')
    data = []
    for scope,rows in tables:
        scope = tuple(scope)
        if len(scope)!=len(set(scope)) or any(type(i)!=int or not 0<=i<len(sizes) for i in scope):
            raise ValueError('invalid scope')
        rows = tuple(sorted(set(map(tuple,rows))))
        if any(len(t)!=len(scope) or any(type(x)!=int or not 0<=x<sizes[i]
                                        for i,x in zip(scope,t)) for t in rows):
            raise ValueError('invalid tuple')
        data.append((scope,rows))
    return sizes,tuple(data)


@dataclass(frozen=True)
class Alphabet:
    positions: tuple
    classes: tuple
    tests: tuple


@dataclass(frozen=True)
class Encoding:
    original_size: int
    symbols: tuple
    tables: tuple

    @property
    def sizes(self):
        return tuple(len(s.classes) for s in self.symbols)

    def decode(self,answer):
        if len(answer)!=len(self.symbols):
            raise ValueError('invalid answer length')
        x = [0]*self.original_size
        for s,k in zip(self.symbols,answer):
            for i,v in zip(s.positions,s.classes[k][0]):
                x[i] = v
        return tuple(x)


def _learn(block,incident,data,merge):
    # Only patterns occurring in at least one local table need a name.
    # A missing pattern has an empty fiber in that table.
    tests = defaultdict(set)
    patterns = set()
    for index in incident:
        scope,rows = data[index]
        cols = [scope.index(i) for i in block]
        rest = [k for k in range(len(scope)) if k not in cols]
        for row in rows:
            p = tuple(row[k] for k in cols)
            patterns.add(p)
            tests[index,tuple(row[k] for k in rest)].add(p)
    if not merge:
        return Alphabet(block,tuple((p,) for p in sorted(patterns)),())
    parts = [tuple(sorted(patterns))]
    trace = []
    for (index,rest),accepted in sorted(tests.items()):
        refined = []
        recorded = False
        for part in parts:
            yes = tuple(x for x in part if x in accepted)
            no = tuple(x for x in part if x not in accepted)
            if yes and no:
                if not recorded:
                    trace.append((index,rest,yes[0],no[0]))
                    recorded = True
                refined.extend((yes,no))
            else:
                refined.append(part)
        parts = refined
        if len(parts)==len(patterns):
            break
    return Alphabet(block,tuple(sorted(parts)),tuple(trace))


def compile_tables(sizes,tables,*,merge=True):
    """Derive blocks by table incidence. Return None for a direct contradiction."""
    sizes,data = normalize(sizes,tables)
    if any(not rows for _,rows in data):
        return None
    uses = defaultdict(list)
    for j,(scope,_) in enumerate(data):
        for x in scope:
            uses[x].append(j)
    blocks = defaultdict(list)
    for x in sorted(uses):
        blocks[tuple(uses[x])].append(x)
    symbols = tuple(_learn(tuple(block),incident,data,merge)
                    for incident,block in blocks.items())
    owner = {i:k for k,s in enumerate(symbols) for i in s.positions}
    code = [{p:c for c,group in enumerate(s.classes) for p in group} for s in symbols]
    out = []
    for scope,rows in data:
        idx = tuple(sorted({owner[i] for i in scope}))
        picks = {k:tuple(scope.index(i) for i in symbols[k].positions) for k in idx}
        projected = {tuple(code[k][tuple(row[i] for i in picks[k])] for k in idx)
                     for row in rows}
        out.append((idx,tuple(sorted(projected))))
    return Encoding(len(sizes),symbols,tuple(out))


def verify_encoding(sizes,tables,encoding):
    """Independent replay. Verify context tests, maximal merging and exact quotient."""
    sizes,data = normalize(sizes,tables)
    if encoding is None:
        return any(not rows for _,rows in data)
    if encoding.original_size!=len(sizes):
        return False
    expected = defaultdict(list)
    for x in range(len(sizes)):
        idx = tuple(j for j,(scope,_) in enumerate(data) if x in scope)
        if idx:
            expected[idx].append(x)
    if [tuple(g) for g in expected.values()]!=[s.positions for s in encoding.symbols]:
        return False
    owner = {}
    names = []
    for i,s in enumerate(encoding.symbols):
        support = defaultdict(set)
        for j,(scope,rows) in enumerate(data):
            if s.positions[0] not in scope:
                continue
            for row in rows:
                z = dict(zip(scope,row))
                key = tuple(z[v] for v in s.positions)
                context = tuple(z[v] for v in scope if v not in s.positions)
                support[key].add((j,context))
        distinct = defaultdict(list)
        for k,v in support.items():
            distinct[frozenset(v)].append(k)
        if tuple(sorted(tuple(sorted(c)) for c in distinct.values()))!=s.classes:
            return False
        histories = {p:0 for p in support}
        for j,rest,a,b in s.tests:
            if a not in support or b not in support or histories[a]!=histories[b]:
                return False
            if (j,rest) not in support[a] or (j,rest) in support[b]:
                return False
            histories = {p:(h<<1)|int((j,rest) in support[p]) for p,h in histories.items()}
        if len(set(histories.values()))!=len(s.classes):
            return False
        names.append({p:k for k,c in enumerate(s.classes) for p in c})
        owner.update({v:i for v in s.positions})
    rebuilt = []
    for scope,rows in data:
        ids = tuple(sorted(set(map(owner.get,scope))))
        projected = set()
        for t in rows:
            z = dict(zip(scope,t))
            projected.add(tuple(names[i][tuple(z[v] for v in encoding.symbols[i].positions)]
                                for i in ids))
        rebuilt.append((ids,tuple(sorted(projected))))
    return tuple(rebuilt)==encoding.tables


def valid(sizes,data,x):
    return len(x)==len(sizes) and all(0<=v<d for v,d in zip(x,sizes)) and all(
        tuple(x[i] for i in scope) in rows for scope,rows in data)


def events(sizes,tables,*,share=True):
    """Name each allowed tuple. Merge names forced equivalent by singleton fibers."""
    sizes,data = normalize(sizes,tables)
    parent = {}
    by_label = defaultdict(list)
    for j,(scope,rows) in enumerate(data):
        for k,t in enumerate(rows):
            parent[j,k] = (j,k)
            for i,x in zip(scope,t):
                by_label[i,x,j].append((j,k))

    def root(a):
        while parent[a]!=a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    if share:
        seeds = {}
        for (i,x,j),names in by_label.items():
            if len(names)==1:
                a = root(names[0])
                b = root(seeds.setdefault((i,x),a))
                parent[a] = b
    ids = {}
    values = defaultdict(dict)
    labels = defaultdict(lambda:defaultdict(int))
    units = []
    dead = 0
    for j,(scope,rows) in enumerate(data):
        group = 0
        for k,t in enumerate(rows):
            a = ids.setdefault(root((j,k)),1<<len(ids))
            if group & a:
                dead |= a
            group |= a
            for i,x in zip(scope,t):
                if values[a].setdefault(i,x)!=x:
                    dead |= a
                labels[i][x] |= a
        units.append(group)
    live = ((1<<len(ids))-1) & ~dead
    forbidden = {x:0 for x in bitlist(live)}
    for g in units:
        for a in bitlist(g & live):
            forbidden[a] |= g ^ a
    for buckets in labels.values():
        for value,mask in buckets.items():
            other = 0
            for z,choices in buckets.items():
                if z!=value:
                    other |= choices
            for a in bitlist(mask & live):
                forbidden[a] |= other
    allowed = {a:live & ~f for a,f in forbidden.items()}

    def decode(chosen):
        result = [0]*len(sizes)
        for a in bitlist(chosen):
            for i,x in values[a].items():
                result[i] = x
        return tuple(result)

    return live,units,allowed,decode,len(parent),len(ids)


def event_pass(sizes,tables,*,trials=0,share=True):
    """Run the existing pair rule and optional non-nested refutations on tuple events."""
    sizes,tables = normalize(sizes,tables)
    live,units,allowed,decode,raw,count = events(sizes,tables,share=share)
    stats = Counter(tuples=raw,names=count)
    if type(trials)!=int or trials<0:
        raise ValueError('nonnegative trial budget required')
    while True:
        if not units:
            return 'sat',(0,)*len(sizes),dict(stats)
        if not live or not all(g & live for g in units):
            return 'unsat',None,dict(stats)
        live,allowed = filter_pairs(live,units,{a:allowed[a] & live for a in bitlist(live)})
        if not live:
            return 'unsat',None,dict(stats)
        remaining = sorted({g & live for g in units if (g & live).bit_count()>1},
                           key=lambda g:(g.bit_count(),g))
        if not remaining:
            answer = decode(live)
            if not valid(sizes,tables,answer):
                raise ArithmeticError('invalid tuple reconstruction')
            return 'sat',answer,dict(stats)
        for a in dict.fromkeys(a for g in remaining for a in bitlist(g)):
            if stats['trials']>=trials:
                return 'unknown',None,dict(stats)
            stats['trials'] += 1
            mask = allowed[a] & live
            if not filter_pairs(mask,units,{b:allowed[b] & mask for b in bitlist(mask)})[0]:
                live ^= a
                stats['refutations'] += 1
                break
        else:
            return 'unknown',None,dict(stats)


def discover(sizes,tables,*,trials=0,replay=True):
    """Try the two new representations after the prior engine stalls."""
    sizes,data = normalize(sizes,tables)
    before = decide(sizes,data)
    if before['status']!='unknown':
        return dict(stage='original',**before)
    enc = compile_tables(sizes,data)
    if replay and not verify_encoding(sizes,data,enc):
        raise ArithmeticError('invalid alphabet certificate')
    if enc is None:
        return dict(stage='alphabet',status='unsat',answer=None)
    info = dict(blocks=len(enc.symbols),patterns=sum(len(c) for s in enc.symbols for c in s.classes),
                symbols=sum(enc.sizes),splits=sum(len(s.tests) for s in enc.symbols))
    changed = any(len(s.positions)>1 or any(len(c)>1 for c in s.classes)
                  for s in enc.symbols)
    if changed:
        after = decide(enc.sizes,enc.tables)
        if after['status']!='unknown':
            if after['status']=='sat':
                after['answer'] = enc.decode(after['answer'])
                if not valid(sizes,data,after['answer']):
                    raise ArithmeticError('invalid decoded answer')
            return dict(stage='alphabet',alphabet=info,**after)
    status,x,stats = event_pass(sizes,data,trials=trials)
    return dict(stage='events',alphabet=info,status=status,answer=x,events=stats)


if __name__=='__main__':
    request = json.load(sys.stdin)
    print(json.dumps(discover(request['sizes'],request['relations'],
                              trials=request.get('trials',0))))
