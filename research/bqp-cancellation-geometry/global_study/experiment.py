"""Run in a fresh directory, or pass a new output path. No reference or score input."""
import csv, json, os, random, resource, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT/'scaling_challenge'))
from run import sha, generate, inputs, fingerprint, CPU, ADDRESS
from global_measurement import solve

FIELDS = 'track n i sha256 gates method label probability triples collected checks shifts active edges pairs original_variables folds variables width entries wall_ms cpu_ms peak_KiB'.split()
DIGEST = '61dd064bbe77fa4a50424eb1f679d97b2f390ab3ea5f8036c9dd0c1fe736723c'


def challenge(kind):
    if kind in ('replay','fresh'):
        seed = ((ROOT/'scaling_challenge' if kind=='replay' else HERE)/'seed.txt').read_text().strip()
        for track,n,i in inputs():
            g,o = generate(seed,track,n,i)
            yield track,n,i,g,o
    elif kind=='mix':
        seed = (HERE/'seed.txt').read_text().strip()
        for n in (10,14,18,20):
            for i in range(24):
                r = random.Random(sha(f'{seed}:mix:{n}:{i}'.encode()))
                data = list(range(n))
                r.shuffle(data)
                o = data.pop()
                g = [('H',q) for q in r.sample(data,n//2)]
                for _ in range(n*(2 if i<12 else 4)):
                    name = r.choice(('H','CX','CCX','CCX','X'))
                    if name=='H' and sum(t[0]=='H' for t in g)>=56:
                        name = 'CX'
                    g.append((name,*r.sample(data,dict(H=1,CX=2,CCX=3,X=1)[name])))
                # Two disjoint parities feed the final nonlinear gate.
                for j in range(2,len(data)):
                    g.append(('CX',data[j],data[j%2]))
                g += [('CCX',data[0],data[1],o)]+[('X',o)]*r.randrange(2)
                yield 'mix',n,i,g,o
    else:
        raise ValueError(kind)


def predict(g,o):
    # The solver only receives the native gates and designated output.
    resource.setrlimit(resource.RLIMIT_CPU,(CPU,CPU+1))
    resource.setrlimit(resource.RLIMIT_AS,(ADDRESS,ADDRESS))
    wall,cpu = time.perf_counter(),time.process_time()
    a = solve(g,o,entries=2000000,width=16)
    data = dict(wall_ms=round(1000*(time.perf_counter()-wall),3),
                cpu_ms=round(1000*(time.process_time()-cpu),3),
                peak_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                method=a.get('method','limit'),label=a['label'],
                probability=str(a['probability']) if 'probability' in a else '')
    data.update({k:v for k,v in a['stats'].items() if k in FIELDS and k!='gates'})
    return data


def isolate(g,o):
    rd,wr = os.pipe()
    pid = os.fork()
    if pid==0:
        os.close(rd)
        try:
            data = predict(g,o)
        except Exception as exc:
            print(repr(exc),file=sys.stderr,flush=True)
            data = dict(method='error',label='ERROR')
        os.write(wr,json.dumps(data).encode())
        os._exit(0)
    os.close(wr)
    with os.fdopen(rd) as f:
        raw = f.read()
    _,status = os.waitpid(pid,0)
    if status or not raw:
        return dict(method='failed',label='ERROR')
    return json.loads(raw)


def run(kind, path):
    if sha((ROOT/'global_measurement.py').read_bytes()) != DIGEST:
        raise ValueError('solver hash mismatch')
    if sha((ROOT/'bqp_experiment_v5.py').read_bytes().rstrip(b'\n')+b'\n') != (
            'bd685ba8dcaceafd356e0024900270c713c95aea8dbefeff991f05550e7ffbe3'):
        raise ValueError('gate module hash mismatch')
    if sha((ROOT/'scaling_challenge/run.py').read_bytes()) != (
            '855b2d3669a1a6477427dbc8de2b83e771acdc6bde12590df93d40c8b22264de'):
        raise ValueError('generator hash mismatch')
    with path.open('x') as f:
        writer = csv.DictWriter(f,fieldnames=FIELDS,lineterminator='\n')
        writer.writeheader()
        for track,n,i,g,o in challenge(kind):
            data = isolate(g,o)
            data.update(track=track,n=n,i=i,gates=len(g),sha256=fingerprint(g,o))
            writer.writerow(data)
            f.flush()
            if not i:
                print(kind,track,n,flush=True)
    print(sha(path.read_bytes()),path.name)


if __name__=='__main__':
    run(sys.argv[1],Path(sys.argv[2]) if len(sys.argv)>2 else HERE/(sys.argv[1]+'.csv'))
