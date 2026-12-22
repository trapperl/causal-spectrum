"""Opt-in equation discovery for explicit tables, independent of puzzle geometry."""
from dataclasses import asdict
import json
import sys

from .invent import learn,solve
from .invent_integer import invariants, solve_integer


def decide(sizes,tables):
    sizes = tuple(sizes)
    tables = tuple((tuple(scope),tuple(map(tuple,rows))) for scope,rows in tables)
    trace = []
    for degree in (1,2):
        status,answer,stats = solve(sizes,tables,degree=degree)
        trace.append(dict(field=2,degree=degree,status=status,stats=stats))
        if status!='unknown':
            break
    else:
        status,answer,laws = solve_integer(sizes,tables,construct=True)
        trace.append(dict(field='integers',status=status,modulus_counts=laws))
    if status=='sat' and any(tuple(answer[i] for i in scope) not in rows
                             for scope,rows in tables):
        raise ArithmeticError('failed witness verification')
    return dict(status=status,answer=answer,trace=trace)


def run(request):
    sizes = tuple(request['sizes'])
    if 'allowed' in request:
        rows = tuple(map(tuple,request['allowed']))
        m = learn(sizes,rows,degree=request.get('degree',3))
        keys,laws = invariants(sizes,rows)
        return dict(binary=asdict(m),integer_features=keys,integer_laws=laws)
    return decide(sizes,request['relations'])


if __name__=='__main__':
    print(json.dumps(run(json.load(sys.stdin))))
