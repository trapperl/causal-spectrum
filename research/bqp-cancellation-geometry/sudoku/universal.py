"""Run the same decision and witness solver on several explicit formats."""
from dataclasses import asdict
import json
import sys
from . import encodings_xor as enc
from .xor_solver import solve


def enhanced(rows,target=0,*,search=True):
    from .postpone import discover
    r = solve(rows,target,search=False)
    if r.status!='unknown':
        r.stats['stage'] = 'original'
        return r
    r = discover(rows,target,cycle_width=3)
    if r.status!='unknown':
        r.stats['stage'] = 'postpone'
        return r
    if rows and all(rows) and sum(max(map(int.bit_count,row)) for row in rows)==target.bit_count():
        r = discover(rows,target,drop=False,trials=64)
        if r.status!='unknown':
            r.stats['stage'] = 'probes'
            return r
    if search:
        r = solve(rows,target)
        r.stats['stage'] = 'search'
    return r


def run(request,*,search=True,discovery=False,transforms=False):
    kind = request.get('kind','xor')
    if kind=='sudoku':
        problem = enc.sudoku(request['grid'])
    elif kind=='3sat':
        problem = enc.sat3(request['variables'],request['clauses'])
    elif kind=='coloring':
        problem = enc.coloring(request['vertices'],request['edges'],request.get('colors',3))
    elif kind=='tables':
        problem = enc.tables(request['sizes'],request['relations'])
    elif kind=='xor':
        problem = enc.Instance(tuple(tuple(r) for r in request['rows']),
                               request.get('target',0),())
    else:
        raise ValueError('unknown problem kind')
    if transforms:
        from .transforms import transform
        result = transform(problem.rows,problem.target)
        result.stats['stage'] = 'transforms'
    if not transforms or (result.status=='unknown' and (search or discovery)):
        result = (enhanced if discovery else solve)(problem.rows,problem.target,search=search)
    answer = asdict(result)
    if kind!='xor':
        answer['witness'] = problem.decode(result)
    return answer


if __name__=='__main__':
    if set(sys.argv[1:])-{'--no-search','--discover','--transforms'}:
        sys.exit('usage: python -m sudoku.universal [--no-search] [--discover] [--transforms] < problem.json')
    try:
        result = run(json.load(sys.stdin),search='--no-search' not in sys.argv,
                     discovery='--discover' in sys.argv,transforms='--transforms' in sys.argv)
    except (AttributeError,KeyError,TypeError,ValueError) as exc:
        sys.exit(f'invalid problem ({exc})')
    print(json.dumps(result))
