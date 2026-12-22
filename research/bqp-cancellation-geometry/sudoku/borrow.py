"""Certify changes of representation using a second input, then lift one witness."""
from collections import defaultdict
from itertools import combinations

from . import local_maps,tight
from .arithmetic import Inconsistent,propagate
from .conditional import binary
from .partners import filter_pairs
from .transforms import reflections


def packed(rows,bad):
    bits = {x:1<<k for k,x in enumerate(x for r in rows for x in r)}
    groups = {i:sum(bits[x] for x in r) for i,r in enumerate(rows)}
    allbits = sum(groups.values())
    allowed = {b:allbits^sum(bits[y] for y in bad[x] if y in bits)
               for x,b in bits.items()}
    return bits,groups,allowed


def terminal(rows,bad):
    """Exact for domains of size at most two, including empty domains."""
    if not rows:
        return ()
    if any(not r for r in rows):
        return None
    if any(len(r)>2 for r in rows):
        raise ValueError('not binary')
    bits,groups,al = packed(rows,bad)
    units = list(groups.values())
    live,al = filter_pairs(sum(units),units,al)
    if not live:
        return None
    chosen = binary(live,units,al)
    return tuple(next(x for x in r if bits[x]&chosen) for r in rows)


def valid(rows,bad,choice):
    return len(choice)==len(rows) and all(x in r for x,r in zip(choice,rows)) and all(
        y not in bad[x] for x,y in combinations(choice,2))


def adjacency(rows,bad):
    owner = {x:i for i,r in enumerate(rows) for x in r}
    return [{owner[y] for x in r for y in bad[x] if y in owner and owner[y]!=i}
            for i,r in enumerate(rows)]


def swaps(rows,bad):
    """Convert the project's simultaneous reflection basis back to option IDs."""
    bits,groups,allowed = packed(rows,bad)
    names = {x:k for k,x in bits.items()}
    for m in reflections(groups,allowed):
        yield sorted((names[x],names[y]) for x,y in m.items() if x<y)


def normalizes(rows,bad,i,maps):
    """Can move any pivot option to the first via verified involutions."""
    owner = {x:j for j,r in enumerate(rows) for x in r}
    orbit = defaultdict(set)
    for pairs in maps:
        f = {}
        for x,y in pairs:
            if x not in owner or y not in owner or owner[x]!=owner[y] or x in f or y in f:
                return False
            f[x],f[y] = y,x
            if owner[x]==i:
                orbit[x].add(y)
                orbit[y].add(x)
        for x in owner:
            if any(f.get(y,y) not in bad[f.get(x,x)] for y in bad[x] if y in owner):
                return False
    reached = {rows[i][0]}
    todo = list(reached)
    while todo:
        more = orbit[todo.pop()]-reached
        reached.update(more)
        todo.extend(more)
    return len(reached)==len(rows[i])


def make_step(rows,bad,adj,p,maps):
    pin = rows[p][0]
    drop = sorted(adj[p])
    keep = sorted(set(range(len(rows)))-{p}-set(drop))
    if not drop or not keep or any(adj[i]&adj[p] for i in drop):
        return None
    maps = [m for m in maps if any(x in rows[p] for x,y in m)]
    if not normalizes(rows,bad,p,maps):
        return None
    free = {j:tuple(y for y in rows[j] if y not in bad[pin]) for j in drop}
    if not all(free.values()):
        return None
    # To replace x by c on input (x,y), all retained neighbors that
    # would forbid c must already be ruled out by x or y.
    others = {i:{a for h in keep if h!=i for a in rows[h]} for i in keep}
    down = []
    for i in keep:
        menu = []
        for x in rows[i]:
            for j in drop:
                values = []
                for y in free[j]:
                    if y in bad[x]:
                        continue
                    c = next((c for c in rows[i] if c!=x and
                              (bad[c]&others[i])-bad[x]<=bad[y]),None)
                    if c is None:
                        break
                    values.append((y,c))
                else:
                    menu.append((x,j,values))
                    break
        if not menu:
            return None
        down.append(menu[0])
    small = [tuple(x for x in rows[i] if x!=rule[0]) for i,rule in zip(keep,down)]
    retained = {x for r in small for x in r}
    up = []
    for j in drop:
        for source,r in zip(keep,small):
            values = []
            for x in r:
                y = next((y for y in free[j] if bad[y]&retained<=bad[x]),None)
                if y is None:
                    break
                values.append((x,y))
            else:
                up.append((source,values))
                break
        else:
            return None
    return dict(pivot=p,swaps=maps,down=down,up=up)


def compatible_outputs(tables,bad):
    """Each row lists pairs (tuple of required inputs, resulting output)."""
    for left,right in combinations(tables,2):
        for u,x in left:
            for v,y in right:
                if y in bad[x] and all(b not in bad[a] for a in u for b in v):
                    return False
    return True


def checked_step(rows,bad,record):
    """Directly verify both local maps, independent of the discovery criteria."""
    p = record['pivot']
    if not 0<=p<len(rows) or not normalizes(rows,bad,p,record['swaps']):
        raise ValueError('bad normalization')
    pin = rows[p][0]
    drop = sorted(adjacency(rows,bad)[p])
    keep = sorted(set(range(len(rows)))-{p}-set(drop))
    if not keep or not drop:
        raise ValueError('empty side')
    small,down = [],[]
    for i,(x,j,values) in zip(keep,record['down'],strict=True):
        if x not in rows[i] or j not in drop:
            raise ValueError('bad input')
        r = tuple(z for z in rows[i] if z!=x)
        expected = set(rows[j])-bad[x]-bad[pin]
        if not r or {v for v,c in values}!=expected or any(c not in r for v,c in values):
            raise ValueError('bad forward table')
        down.append([((z,),z) for z in r]+[((x,v),c) for v,c in values])
        small.append(r)
    if not compatible_outputs(down,bad):
        raise ValueError('unverified forward map')
    up = [[((),pin)]]+[[((z,),z) for z in r] for r in small]
    for j,(i,values) in zip(drop,record['up'],strict=True):
        if (i not in keep or {x for x,y in values}!=set(small[keep.index(i)])
                or any(y not in rows[j] for x,y in values)):
            raise ValueError('bad reverse table')
        up.append([((x,),y) for x,y in values])
    if not compatible_outputs(up,bad):
        raise ValueError('unverified reverse map')
    return tuple(small)


def lift(rows,bad,record,choice):
    p = record['pivot']
    drop = sorted(adjacency(rows,bad)[p])
    keep = sorted(set(range(len(rows)))-{p}-set(drop))
    result = {p:rows[p][0],**dict(zip(keep,choice,strict=True))}
    for j,(i,values) in zip(drop,record['up'],strict=True):
        result[j] = dict(values)[result[i]]
    return tuple(result[i] for i in range(len(rows)))


def find_step(rows,bad):
    if not rows or min(map(len,rows))<3:
        return None
    adj = adjacency(rows,bad)
    maps = list(swaps(rows,bad))
    for p in sorted(range(len(rows)),key=lambda i:-len(adj[i])):
        step = make_step(rows,bad,adj,p,maps)
        if step:
            try:
                checked_step(rows,bad,step)
            except ValueError:
                continue
            return step
    return None


def parity_branches(rows,bad):
    """Use every possible value of one pivot, with no symmetry assumption."""
    adj = adjacency(rows,bad)
    for p in sorted(range(len(rows)),key=lambda i:-len(adj[i])):
        proofs = []
        for x in rows[p]:
            proof = local_maps.discover(local_maps.pinned(rows,bad,x),bad)
            if proof is None:
                break
            proofs.append(proof)
        else:
            return dict(pivot=p,cases=proofs)
    return None


def replay(rows,bad,cert):
    history = []
    for step in cert['steps']:
        history.append((rows,step))
        rows = checked_step(rows,bad,step)
    end = cert['end']
    if end=='binary':
        choice = terminal(rows,bad)
        if choice is None:
            return 'unsat',None
    elif end=='empty' and any(not r for r in rows):
        return 'unsat',None
    elif isinstance(end,dict):
        p = end['pivot']
        if not 0<=p<len(rows):
            raise ValueError('invalid pivot')
        for x,proof in zip(rows[p],end['cases'],strict=True):
            if not local_maps.check(local_maps.pinned(rows,bad,x),bad,proof):
                raise ValueError('invalid parity certificate')
        return 'unsat',None
    elif end=='unknown':
        return 'unknown',None
    else:
        raise ValueError('invalid end')
    if not valid(rows,bad,choice):
        raise ArithmeticError('bad terminal selection')
    for rows,step in reversed(history):
        choice = lift(rows,bad,step,choice)
        if not valid(rows,bad,choice):
            raise ArithmeticError('bad reconstruction')
    return 'sat',choice


def solve(rows,bad,*,reduce=True,parity=True):
    """One path of verified reductions. No complete search fallback."""
    start = rows
    steps = []
    while rows and all(rows) and max(map(len,rows))>2 and reduce:
        record = find_step(rows,bad)
        if record is None:
            break
        rows = checked_step(rows,bad,record)
        steps.append(record)
    if any(not r for r in rows):
        end = 'empty'
    elif all(len(r)<=2 for r in rows):
        end = 'binary'
    elif parity:
        end = parity_branches(rows,bad) or 'unknown'
    else:
        end = 'unknown'
    cert = dict(steps=steps,end=end)
    return *replay(start,bad,cert),cert


def requests(joined):
    """Read guarded rows as a necessary binary network, with no color labels."""
    groups = defaultdict(list)
    for g in joined:
        if len(g)>=4 and len({abs(x) for x in g})==len(g):
            for a in g:
                groups[a].append(tuple(x for x in g if x!=a))
    for a in sorted(groups,key=lambda v:-len(groups[v])):
        rows = groups[a]
        if len(rows)<2 or len({abs(x) for r in rows for x in r})!=sum(map(len,rows)):
            continue
        yield a,local_maps.network(rows,tight.conflicts(joined))


def replay_guard(joined,guard,cert):
    for a,(rows,bad) in requests(joined):
        if a==guard:
            if "projection" in cert or "palettes" in cert:
                from .substitutions import run
                return run(rows,bad,cert)[:2]
            if "joint" in cert:
                from .joint import replay as joint_replay
                return joint_replay(rows,bad,cert)
            if "focus" in cert:
                from .focus import replay as focus_replay
                return focus_replay(rows,bad,cert)
            if "phase" in cert:
                from .phases import replay as phase_replay
                return phase_replay(rows,bad,cert)
            return replay(rows,bad,cert)
    raise ValueError('no such guard')


def signed(equations,*,witness=False,reduce=True,parity=True,engine=solve):
    reduced,mapping = tight.contract(equations)
    joined = tight.canonical(tight.join_chains(reduced))
    records = []
    fixed = {}
    def decode(trial):
        return {x:int(trial[abs(y)]==(y>0)) for x,y in mapping.items() if abs(y) in trial}
    for guard,(rows,bad) in requests(joined):
        status,choice,record = engine(rows,bad,reduce=reduce,parity=parity)
        if status=='unsat':
            records.append((guard,record))
            if fixed.setdefault(abs(guard),int(guard>0))!=int(guard>0):
                raise Inconsistent('opposite guard requirements')
        elif witness and status=='sat':
            trial = {abs(guard):int(guard<0)}
            trial.update({abs(x):int(x>0) for x in choice})
            try:
                propagate(list(joined)+reduced,trial)
                out = decode(trial)
                propagate(equations,out)
            except Inconsistent:
                continue
            # A solution to this subnetwork alone need not extend.
            if all(all(abs(x) in out for x in g) and
                   sum(out[abs(x)]==(x>0) for x in g)==1 for g in equations):
                return out,dict(enumerate(joined)),[(guard,record)]
    propagate(list(joined)+reduced,fixed)
    return decode(fixed),dict(enumerate(joined)),records


def deductions(equations):
    """Automatic fallback when the tight-group pass makes no deduction."""
    first = tight.deductions(equations)
    if first[0]:
        return first
    return signed(equations)


def construct(equations):
    """For requesting one answer via balance.strip only, never for pruning."""
    return signed(equations,witness=True)
