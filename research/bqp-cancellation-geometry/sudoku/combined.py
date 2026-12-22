"""Deduction pipeline for ordinary grids and the compressed Latin-strip experiments."""
from collections import Counter
from . import arithmetic, block_bound, capacity, lift, overlap, partners, reuse, rounding, squares, thirds
from .sudoku import bitlist, read, reduce_grid, singles, start, structure


def compressed(holes,rows,cols):
    d,starts = thirds.groups(holes,rows,cols)
    equations = squares.canonical(tuple(d.find(x) for x in g) for g in d.long)
    return equations,d,starts


def strip(holes,rows,cols,*,mode="combined",steps=160):
    """Modes allow matched comparisons with row joining and local cuts switched off."""
    if mode not in ("combined","capacity","raw","joined","local","overlap","before","conditional","counts","reuse","blocks"):
        raise ValueError('unknown mode')
    eqs,d,starts = compressed(holes,rows,cols)
    fixed = {} if mode in ("counts","reuse","blocks") else arithmetic.binary_moves(arithmetic.from_groups(eqs))
    arithmetic.propagate(eqs,fixed)
    report = dict(linear=len(fixed),method='linear',proof=None)
    def force(lit,method,certificate):
        if fixed.get(abs(lit),int(lit>0))!=int(lit>0):
            raise arithmetic.Inconsistent('contradiction')
        fixed[abs(lit)] = int(lit>0)
        arithmetic.propagate(eqs,fixed)
        report.update(method=method,proof=certificate)
    variables = {abs(x) for g in eqs for x in g}
    if len(fixed)<len(variables):
        working = eqs if mode=='raw' else capacity.join_chains(eqs)
        if mode in ('combined','before','capacity'):
            for x,targets,parts in capacity.bottlenecks(working):
                force(x,'cliques',(len(targets),len(parts)))
        if len(fixed)<len(variables) and mode in ('combined','before','local'):
            for cert in rounding.cuts(eqs,steps):
                if not rounding.verify_cut(eqs,cert):
                    raise ArithmeticError('invalid local certificate')
                force(cert[0],'local',cert)
                break
        if len(fixed)<len(variables) and mode in ('combined','overlap','conditional','counts','reuse','blocks'):
            for guard,model in overlap.guarded(eqs):
                if abs(guard) in fixed:
                    continue
                if mode=='blocks':
                    result = block_bound.discover(model)
                    if result:
                        power,bound = result
                        if not block_bound.check(model,bound):
                            raise ArithmeticError('invalid block proof')
                        report['power'] = power
                        force(guard,'blocks',[guard,bound])
                        break
                    continue
                cert = overlap.counting(model) if mode in ('combined','counts') else None
                if not cert and mode in ('combined','reuse'):
                    bound = reuse.discover(model,numeric=mode=='combined')
                    if bound is not None:
                        if not reuse.check(model,bound):
                            raise ArithmeticError('invalid reused proof')
                        force(guard,'reuse',[guard,bound])
                        break
                if not cert and mode not in ('counts','reuse'):
                    cert = overlap.discover(model)
                if not cert and mode in ('combined','conditional'):
                    cert = overlap.conditioned(model)
                if cert is not None:
                    if not overlap.check(model,cert):
                        raise ArithmeticError('invalid overlapping cover')
                    force(guard,'overlap',[guard,cert])
                    break
        if len(fixed)<len(variables) and mode in ('combined','before','raw','joined'):
            ranked = [x for x in squares.priorities(working) if abs(x) not in fixed]
            if ranked:
                pin = -ranked[0]
                try:
                    w,stats = squares.discover(working,pin,steps=steps)
                except arithmetic.Inconsistent:
                    force(-pin,'integer rejection',pin)
                    w,stats = None,{'calls':0}
                report['search'] = stats
                if w is not None and squares.verify(working,pin,w):
                    force(-pin,'squares',(pin,w))
    answer = {}
    for (i,j),start_id in starts.items():
        for v,color in enumerate(sorted(rows[i]&cols[j]),start_id):
            x = d.find(v)
            if fixed.get(abs(x))==int(x>0):
                if (i,j) in answer:
                    raise arithmetic.Inconsistent('duplicate assignment')
                answer[i,j] = color
    return answer,report


def table(n,mask,known):
    gs,cs = structure(n)
    mask,allowed = partners.support(n,mask,known)
    if not mask or read(n,mask):
        return mask,[],[]
    units = sorted({tuple(x.bit_length() for x in bitlist(g&mask))
                    for g in gs if (g&mask).bit_count()>1},key=lambda g:(len(g),g))
    active = {1<<(x-1) for g in units for x in g}
    bits = sum(active)
    extra = [(x.bit_length(),y.bit_length()) for x in sorted(active)
             for y in bitlist(bits & ~cs[x.bit_length()-1] & ~allowed[x]) if x<y]
    return mask,units,extra


def deduce(grid,*,attempts=8,steps=100,products=True,covers=False,sos=True):
    """Use only certified eliminations. No recursive fallback. Return mask and trace."""
    n,mask = start(grid)
    gs,cs = structure(n)
    known = set()
    projected = False
    log = []
    while mask:
        mask = singles(n,mask)
        if not mask or read(n,mask):
            break
        mask = arithmetic.integers(n,mask,Counter())
        if not mask or read(n,mask):
            log.append(('integers',mask.bit_count()))
            break
        mask = reduce_grid(n,mask,[])
        if not mask or read(n,mask):
            log.append(('binary',mask.bit_count()))
            break
        mask,units,extra = table(n,mask,known)
        log.append(('support',mask.bit_count(),len(extra)))
        if not units:
            break
        ids = list(dict.fromkeys(x for g in units for x in g))
        if len(ids)>320:
            log.append(('budget',len(ids)))
            break
        known = {(1<<(x-1),1<<(y-1)) for x,y in extra}
        if products and not projected:
            # Share every learned exclusion with the integer product pass.
            projected = True
            before = mask,len(known)
            try:
                for p,(c,g) in lift.products(units,extra):
                    if g==1:
                        continue
                    val = arithmetic.binary_moves({p:(c,g)})[p]
                    bits = tuple(1<<(x-1) for x in p)
                    if val:
                        for x in bits:
                            mask &= ~(cs[x.bit_length()-1]^x)
                    elif len(bits)==1:
                        mask &= ~bits[0]
                    elif not cs[p[0]-1]&bits[1]:
                        known.add(bits)
            except arithmetic.Inconsistent:
                return 0,log+[('lift contradiction',)]
            log.append(('products',mask.bit_count(),len(known)-before[1]))
            if before!=(mask,len(known)):
                continue
        if attempts<=0:
            break
        if covers:
            labels,model = overlap.ordinary(units,extra)
            indices = {x:i for i,x in enumerate(labels)}
        for pin in ids[:attempts]:
            attempts -= 1
            if covers:
                test = overlap.assume(model,indices[pin])
                cert = overlap.discover(test,rounds=5,prefer_shared=False)
                if cert is not None:
                    if not overlap.verify(test,cert):
                        raise ArithmeticError('invalid overlapping cover')
                    log.append(('cover',pin,sum(k=='odd' for _,k,_ in cert[2])))
                    mask &= ~(1<<(pin-1))
                    break
            if not sos:
                log.append(('unknown',pin,0))
                continue
            try:
                w,stats = squares.discover(units,pin,extra,steps=steps)
            except arithmetic.Inconsistent:
                log.append(('integer rejection',pin))
            else:
                if w is None:
                    log.append(('unknown',pin,stats['calls']))
                    continue
                if not squares.verify(units,pin,w,extra):
                    raise ArithmeticError('invalid certificate')
                log.append(('squares',pin,stats['dimension'],stats['calls']))
            mask &= ~(1<<(pin-1))
            break
        else:
            break
    return mask,log


def solve(grid,*,fallback=False,**options):
    """Return status, solution (if unique), and trace. Optional separate exact stages."""
    n,_ = start(grid)
    mask,trace = deduce(grid,**options)
    if not mask:
        return 'impossible',None,trace
    if read(n,mask):
        return 'unique',read(n,mask),trace
    if fallback:
        partial = tuple((m.bit_length()-1)%n+1 if m.bit_count()==1 else 0
                        for g in structure(n)[0][:n*n] for m in [g&mask])
        m,trials = partners.deduce(partial)
        trace.append(('one-step',len(trials)))
        if not m:
            return 'impossible',None,trace
        if read(n,m):
            return 'unique',read(n,m),trace
        from . import nonlinear, shared
        result = nonlinear.solve(partial,limit=5)
        trace.append(('parity',result is not None))
        if result is None:
            report = shared.solve(partial,limit=10000)
            trace.append(('shared states',report.states))
            result = report.answer
        if result is not None:
            if result.count==1:
                return 'unique',read(n,result.forced),trace
            return ('multiple' if result.count else 'impossible'),None,trace
    return 'unresolved',None,trace
