"""Frozen challenge V1. Invoke from the research directory. Linux and Python 3.12."""
import csv, hashlib, json, os, random, resource, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
from invariant_spaces import Plan

FILES = {'invariant_spaces.py':'bf37b433ff763cb2e76a9c33384815e0939c9e04a6652fe87f5ae655b6a6b881',
         'bqp_experiment_v5.py':'33d3bd671103cbb2b70dcd56ef2efb375b011f7d313ae8fb4c8d05986bb81946'}
SIZES = [50, 100, 200, 500, 1000]
LIMIT, WIDTH, ITERATIONS = 1000, 3, 10000
CPU, ADDRESS = 20, 2*1024**3
FIELDS = 'track n i sha256 gates H CCX call low high queries expanded splits joint cpu_ms wall_ms rss_KiB'.split()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def inputs():
    for n in [8,12,16,20]:
        for i in range(40):
            yield 'dense', n, i
    for n in SIZES:
        for kind, count in [('control', 8), ('phase', 24), ('stream', 24)]:
            for i in range(count):
                yield kind, n, i


def dense(n, i, rng):
    w = list(range(n))
    rng.shuffle(w)
    o = w[0]
    g = [('H', q) for q in rng.sample(w, n//2)]
    for _ in range((1 if i < 20 else 4)*n):
        name = rng.choice(('CX','CCX','CCX','X','H'))
        if name == 'H' and sum(t[0]=='H' for t in g) >= 56:
            name = 'CX'
        g.append((name,*rng.sample(w,dict(H=1,X=1,CX=2,CCX=3)[name])))
    # Connected nonlinear readout. No selection by outcome.
    read = []
    j = 1
    while j < n:
        t = rng.choice(w[:j])
        if j+1 < n and rng.randrange(3):
            read.append(('CCX',w[j],w[j+1],t))
            j += 2
        else:
            read.append(('CX',w[j],t))
            j += 1
    return g+read[::-1]+[('X',o)]*rng.randrange(2), o


def stream(n, i, rng):
    # A carried qubit c interacts with fresh triples. No retired wire returns.
    w = list(range(n))
    rng.shuffle(w)
    c = w.pop()
    g = [('H',c)]
    while len(w) >= 3:
        a, b, d = w.pop(), w.pop(), w.pop()
        if rng.randrange(5) == 0:
            g.append(('H', c))
        g += [('H',a), ('H',b), ('CCX',a,b,d), ('H',a)]
        if rng.randrange(2):
            g.append(('X',d))
        if rng.randrange(4):
            g.append(('X',a))
        # Controlled exchange, then an optional controlled phase with the carry.
        g += [('CX',c,d), ('CCX',a,d,c), ('CX',c,d)]
        if rng.randrange(2):
            g += [('H',c),('CX',b,c),('H',c)]
    for a in w:
        g += [('H',a),('H',c),('CX',a,c),('H',c)]
    return g, c


def graph(n, i, rng, nonlinear):
    # Same cycle, linear signs and parity readout for a matched control and phase case.
    w = list(range(n))
    rng.shuffle(w)
    z = rng.sample(w, rng.randrange(n+1))
    order = w.copy()
    rng.shuffle(order)
    g = [('H',q) for q in w]
    for a,b in zip(w,w[1:]+w[:1]):
        g += [('H',b), ('CX',a,b), ('H',b)]
    terms = set()
    def toggle(qs):
        term = tuple(sorted(qs))
        terms.symmetric_difference_update({term})
    if nonlinear:
        # Complement-invariant cubic interactions plus one uncompensated triple.
        # All triples and two disjoint edges on each quartet have constant
        # derivative zero in the all-ones direction.
        for _ in range(n):
            r = rng.sample(w,4)
            for j in range(4):
                toggle(r[:j]+r[j+1:])
            toggle(r[:2])
            toggle(r[2:])
        toggle(rng.sample(w,3))
    ops = sorted(terms) + [(q,) for q in z]
    rng.shuffle(ops)
    for qs in ops:
        t = qs[-1]
        g += [('H',t), (['','X','CX','CCX'][len(qs)],*qs), ('H',t)]
    g += [('H',q) for q in w]
    while len(order)>1:
        g.extend(('CX',a,b) for a,b in zip(order[1::2],order[::2]))
        order = order[::2]
    return g, order[0]


def generate(seed, kind, n, i):
    group = 'graph' if kind in ('phase','control') else kind
    r = random.Random(sha(f'{seed}:{group}:{n}:{i}'.encode()))
    if kind == 'dense':
        return dense(n,i,r)
    if kind == 'stream':
        return stream(n,i,r)
    return graph(n,i,r,kind=='phase')


def fingerprint(g, o):
    return sha(json.dumps([g,o],separators=(',',':')).encode())


def worker(g, o):
    resource.setrlimit(resource.RLIMIT_CPU, (CPU,CPU+1))
    resource.setrlimit(resource.RLIMIT_AS, (ADDRESS,ADDRESS))
    start, cpu = time.perf_counter(), time.process_time()
    p = Plan(g,o,width=WIDTH,limit=LIMIT)
    r = p.forward()
    joint = int(r['label']=='UNRESOLVED' and 'promise_label' not in r)
    if joint:
        r = p.joint(iterations=ITERATIONS)
    lo, hi = r['interval']
    return [r.get('promise_label', r['label']), str(lo), str(hi),
            p.stats['questions'], p.stats['questions']-p.stats['unexpanded'],
            p.stats['partitions'], joint, round(1000*(time.process_time()-cpu),3),
            round(1000*(time.perf_counter()-start),3),
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss]


def isolated(g, o):
    # No result is reused across cases. The parent preloads libraries but never runs the optimizer.
    rd, wr = os.pipe()
    pid = os.fork()
    if not pid:
        os.close(rd)
        try:
            answer = worker(g, o)
        except MemoryError:
            answer = ['MEMORY_LIMIT'] + ['']*9
        except Exception as exc:
            print(repr(exc),file=sys.stderr,flush=True)
            answer = ['ERROR'] + ['']*9
        os.write(wr,json.dumps(answer).encode())
        os._exit(0)
    os.close(wr)
    with os.fdopen(rd) as f:
        reply = f.read()
    _, code, usage = os.wait4(pid,0)
    if not reply:
        return ['SIGNAL_'+str(os.waitstatus_to_exitcode(code))] + ['']*8+[usage.ru_maxrss]
    return json.loads(reply)


def predict(seed):
    import scipy.optimize, scipy.sparse, numpy  # consistent import baseline before fork
    for f, check in FILES.items():
        assert sha((ROOT.parent/f).read_bytes()) == check
    paths = [ROOT/('predictions_'+s+'.csv') for s in ('dense','large')]
    for path in paths:
        with path.open('x') as f:
            out = csv.writer(f,lineterminator='\n')
            out.writerow(FIELDS)
            for kind,n,i in inputs():
                if (kind=='dense') != (path==paths[0]):
                    continue
                g,o = generate(seed,kind,n,i)
                result = isolated(g,o)
                out.writerow([kind,n,i,fingerprint(g,o),len(g),sum(t[0]=='H' for t in g),
                              sum(t[0]=='CCX' for t in g)]+result)
                f.flush()
                if i == 0:
                    print('Running',kind,n,flush=True)
    for path in paths:
        print(path.name,sha(path.read_bytes()))


if __name__=='__main__':
    predict((ROOT/'seed.txt').read_text().strip())
