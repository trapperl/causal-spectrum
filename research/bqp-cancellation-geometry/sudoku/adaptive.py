"""Opt-in discovery pipeline. Each stage starts from a sound representation."""
import json
import sys

from .alphabets import normalize,valid,event_pass
from .invent_engine import decide
from .semantic_blocks import semantic


def solve(sizes,tables,*,trials=0,maps=True,witness=False):
    if type(witness)!=bool:
        raise ValueError('witness must be a boolean')
    if type(maps)!=bool:
        raise ValueError('maps must be a boolean')
    if type(trials)!=int or trials<0:
        raise ValueError('nonnegative trial budget required')
    sizes,data = normalize(sizes,tables)
    trace = []
    for stage,method in [('equations',decide),('representation',semantic)]:
        r = method(sizes,data)
        trace.append(dict(stage=stage,**{k:v for k,v in r.items() if k!='answer'}))
        status,x = r['status'],r['answer']
        if status!='unknown':
            break
    else:
        status,x,stats = event_pass(sizes,data,trials=trials)
        stage = 'probes' if stats.get('trials') else 'events'
        trace.append(dict(stage=stage,status=status,stats=stats))
    if status=='unknown' and maps:
        from .map_search import solve as transform
        status,x,stats = transform(sizes,data)
        stage = 'maps'
        trace.append(dict(stage=stage,status=status,stats=stats))
    if status=='unknown' and witness:
        from .map_witness import construct
        status,x,stats = construct(sizes,data)
        stage = 'witness'
        trace.append(dict(stage=stage,status=status,stats=stats))
    if status=='sat' and not valid(sizes,data,x):
        raise ArithmeticError('invalid witness')
    return dict(status=status,answer=x,stage=stage,trace=trace)


def run(request):
    trials = request.get('trials',0)
    maps = request.get('maps',True)
    witness = request.get('witness',False)
    if 'grid' in request:
        from .invent_boards import tables,read
        n,ids,data = tables(request['grid'])
        result = solve([2]*len(ids),data,trials=trials,maps=maps,witness=witness)
        if result['status']=='sat':
            result['grid'] = read(n,sum(x for x,i in ids.items() if result['answer'][i]))
        return result
    return solve(request['sizes'],request['relations'],trials=trials,maps=maps,witness=witness)


if __name__=='__main__':
    print(json.dumps(run(json.load(sys.stdin))))
