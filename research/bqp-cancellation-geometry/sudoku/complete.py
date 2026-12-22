"""Complete square-box solver. Classify every board and return up to two solutions."""
from collections import Counter
from dataclasses import asdict, dataclass
import json
import sys

from . import arithmetic, band_projection, bands, partners, profile_solver, trellis
from .sudoku import bitlist, start, read, singles, structure


@dataclass(frozen=True)
class Result:
    status: str
    solutions: tuple
    method: str
    count: int | None
    nodes: int
    trials: int
    peak: int


def checked(grid,answers,method,*,count=None,nodes=0,trials=0,peak=0):
    n,b = bands.shape(grid)
    answers = tuple(answers)
    for a in answers:
        if (bands.shape(a)!=(n,b) or 0 in a or not bands.masks(a,n,b) or
                any(x and x!=y for x,y in zip(grid,a))):
            raise ArithmeticError('invalid witness')
    if len(answers)>2 or len(set(answers))!=len(answers):
        raise ArithmeticError('duplicate witnesses or too many results')
    if count is not None and min(2,count)!=len(answers):
        raise ArithmeticError('witness count mismatch')
    if len(answers)<2:
        count = len(answers)
    status = ('impossible','unique','multiple')[len(answers)]
    return Result(status,answers,method,count,nodes,trials,peak)


def search_live(n,live):
    """Iterative exact-cover search. Never count beyond the second completion."""
    units,conflicts = structure(n)
    todo = [live]
    nodes = 0
    answers = []
    while todo and len(answers)<2:
        nodes += 1
        mask = singles(n,todo.pop())
        if not mask:
            continue
        answer = read(n,mask)
        if answer:
            answers.append(answer)
            continue
        best = min((t for g in units if (t:=g&mask).bit_count()>1),key=int.bit_count)
        for x in bitlist(best):
            todo.append(mask&~(conflicts[x.bit_length()-1]^x))
    return answers,nodes


def search_bands(grid,n,b,empty):
    """Use only O(n^2) small masks per board. Ignore every fully empty band."""
    all_digits = (1<<n)-1
    active = [i for i,d in enumerate(grid) if not d and i//(n*b) not in empty]
    todo = [grid]
    answers = []
    nodes = 0
    while todo and len(answers)<2:
        nodes += 1
        g = list(todo.pop())
        rows,cols,boxes = bands.masks(g,n,b)
        while True:
            best = None
            for i in active:
                if g[i]:
                    continue
                r,c = divmod(i,n)
                a = r//b*b+c//b
                options = all_digits&~(rows[r]|cols[c]|boxes[a])
                size = options.bit_count()
                if best is None or size<best[0]:
                    best = (size,i,options,r,c,a)
                if size<=1:
                    break
            if best is None:
                if empty:
                    return bands.extend(g),nodes
                answers.append(tuple(g))
                break
            size,i,options,r,c,a = best
            if size!=1:
                for bit in bitlist(options):
                    g[i] = bit.bit_length()
                    todo.append(tuple(g))
                break
            g[i] = options.bit_length()
            rows[r] |= options
            cols[c] |= options
            boxes[a] |= options
    return answers,nodes


def solve(grid,*,state_limit=4096,trials=8,algebra=True):
    """No global cutoff. state_limit limits the optional counting pass only."""
    if type(state_limit) is not int or state_limit<0 or type(trials) is not int or trials<0:
        raise ValueError('nonnegative integer work limits required')
    grid = tuple(grid)
    n,b = bands.shape(grid)
    if not bands.masks(grid,n,b):
        return checked(grid,(),'clue conflict')
    if not grid.count(0):
        return checked(grid,[grid],'given')
    transposed = bands.transpose(grid,n)
    empty = bands.blank_bands(grid,n,b)
    other = bands.blank_bands(transposed,n,b)
    flip = len(other)>len(empty)
    if flip:
        empty = other
    if len(empty)==b-1 and grid.count(0)>len(empty)*n*b:
        status,answers,info = band_projection.solve(grid)
        if status!='unknown':
            return checked(grid,answers,'projection + '+info['rule'])
    if n>25 and not empty and state_limit and grid.count(0)<=4*n:
        report = trellis.count(grid,limit=state_limit)
        if report.count is not None:
            return checked(grid,report.solutions,'trellis',count=report.count,peak=report.peak)
    if empty or n>25:
        oriented = transposed if flip else grid
        if oriented.count(0)==len(empty)*n*b:
            answers = bands.extend(oriented)
            method = 'stack matching' if flip else 'band matching'
            nodes = 0
        else:
            answers,nodes = search_bands(oriented,n,b,set(empty))
            method = 'search + matching' if answers and empty else 'cell search'
        if flip:
            answers = [bands.transpose(a,n) for a in answers]
        return checked(grid,answers,method,nodes=nodes)
    live = singles(*start(grid))
    def decided(mask,by,attempts=0):
        if not mask:
            return checked(grid,(),by,trials=attempts)
        a = read(n,mask)
        if a:
            return checked(grid,[a],by,trials=attempts)
    result = decided(live,'singles')
    if result:
        return result
    attempts = peak = 0
    # Do not turn optional algebraic work limits into limits on completeness.
    if algebra and live.bit_count()<=320:
        live = arithmetic.integers(n,live,Counter())
        result = decided(live,'integers')
        if result:
            return result
        live,_ = partners.support(n,live)
        result = decided(live,'pairs')
        if result:
            return result
    if state_limit:
        report = trellis.count_live(n,live,limit=state_limit)
        peak = report.peak
        if report.count is not None:
            return checked(grid,report.solutions,'trellis',count=report.count,peak=peak)
        report = profile_solver.count_live(n,live,state_limit=state_limit)
        if report is not None:
            return checked(grid,report.solutions,'profile trellis',count=report.count,peak=report.peak)
    if algebra and trials and live.bit_count()<=320:
        partial,log = partners.deduce(grid,limit=trials)
        attempts = len(log)
        live = singles(n,live&partial)
        result = decided(live,'pair trials',attempts)
        if result:
            return checked(grid,result.solutions,result.method,trials=attempts,peak=peak)
    answers,nodes = search_live(n,live)
    return checked(grid,answers,'exact cover',nodes=nodes,trials=attempts,peak=peak)


def parse(text):
    if text.strip().startswith('['):
        data = json.loads(text)
        if not isinstance(data,list):
            raise ValueError('expected a JSON array')
        if data and isinstance(data[0],list):
            if any(not isinstance(r,list) or len(r)!=len(data) for r in data):
                raise ValueError('expected a square JSON grid')
            return tuple(x for row in data for x in row)
        return tuple(data)
    s = ''.join(text.split()).replace('.','0')
    if not s.isascii() or not s.isdigit() or len(s)>81:
        raise ValueError('use digits and dots through 9x9, JSON arrays for larger boards')
    return tuple(map(int,s))


if __name__=='__main__':
    try:
        puzzle = parse(sys.argv[1] if len(sys.argv)>1 else sys.stdin.read())
        result = solve(puzzle)
    except ValueError as exc:
        sys.exit(str(exc))
    n,b = bands.shape(puzzle)
    data = asdict(result)
    data['solutions'] = [[a[j:j+n] for j in range(0,len(a),n)] for a in result.solutions]
    print(json.dumps(data))
