"""168B offline runner. Execute only at the reviewed request pin."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import struct
import subprocess
import sys
from time import monotonic_ns

import episodes
import protocol
import score

HERE = Path(__file__).resolve().parent
OUT = Path('runs/168-compound')
SEEDS = dict(training=168701, audit_order=168703, learner=168707,
             smoke_training=168709, smoke_learner=1868731)
GIB = 1 << 30
SEC = 1_000_000_000
WALL = 21540
START = monotonic_ns()
PREVIOUS_MS = 0
STAGE = "initialization"


def check(ok):
    if not ok:
        raise ValueError("protocol check")


def timeout(*_):
    raise TimeoutError()


def elapsed():
    return PREVIOUS_MS + (monotonic_ns() - START)//1_000_000


def deadline(seconds):
    remaining = WALL - elapsed()//1000 - 1
    check(remaining > 0)
    signal.alarm(min(seconds, remaining))


def worker_limits():
    resource.setrlimit(resource.RLIMIT_AS, (10*GIB, 10*GIB))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (128 << 20, 128 << 20))


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def encoded(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':')).encode('ascii') + b'\n'


def write(path, data):
    tmp = path.with_suffix(path.suffix+'.part')
    with tmp.open('xb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def get(path):
    return json.loads(path.read_bytes())


def peak_kib():
    return {k: resource.getrusage(v).ru_maxrss for k,v in
            (('parent',resource.RUSAGE_SELF), ('child',resource.RUSAGE_CHILDREN))}


def check_limits(out):
    resident = peak_kib()
    check(resident['child'] < 10*1024**2 and resident['parent'] < 2*1024**2)
    check(sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) < 800_000_000)
    check(elapsed() < WALL*1000)


def compile_and_test(out):
    for name in ('worker','test_learner','legacy'):
        subprocess.run(['g++','-std=c++17','-Wall','-Wextra','-O2', HERE/(name+'.cpp'),
                        '-o',out/name],check=True,preexec_fn=worker_limits)
    subprocess.run([out/'test_learner'],check=True,preexec_fn=worker_limits)
    subprocess.run([sys.executable,'-B','-m','unittest','discover','-s',HERE,'-p','test_*.py'],
                   env={**os.environ,'CS168_BIN':str(out.resolve())},check=True)


def smoke(out):
    # No audit construction. Include the full proposal schedule and all
    # controls, plus long-gap replay on teaching cues. Scale per operation.
    train = episodes.teaching(0, SEEDS['smoke_training'])
    times = {}
    projected = 0
    for arm in protocol.TRAINED:
        legacy = arm == 'stream'
        teach = train[:512] if legacy else train
        # Exercise all available training probes; tests include both passes.
        probe = teach[::16] if legacy else teach[::32]
        _, stats = protocol.run_arm(out, arm, SEEDS['smoke_learner'], teach, probe, worker_limits)
        steps = stats['fit_ns'] * len(train)//len(teach)
        steps += (stats['total_ns']-stats['fit_ns'])*576//len(probe)
        times[arm] = stats['total_ns']//1_000_000
        projected += steps
        check_limits(out)
    # 50% reserve over the measured work in every world, plus scoring.
    estimate = elapsed() + projected*24//1_000_000 + 300_000
    write(out/'smoke.json',encoded(dict(ms=times,projected_total_ms=estimate,
                                        elapsed_ms=elapsed())))
    print("Training-only smoke complete; projected total seconds",estimate//1000,flush=True)
    check(estimate < WALL*1000)


def input_digest(train,test):
    # No audit truth. Hash exact order and teaching observations.
    h=hashlib.sha256()
    for t in train:
        h.update(protocol.wire(t,protocol.GAP,'full').encode('ascii'))
        h.update(bytes([t.answer]))
    for t in test:
        h.update(protocol.wire(t,protocol.BLIND,'full').encode('ascii'))
    return h.hexdigest()


def result_path(out, world, arm):
    return out/f'w{world:02}-{arm}.bin'


def names(arm):
    return protocol.CUTS if arm=='full' else (arm,)


def one_arm(out, world, arm, train, test, digest):
    results,meta = protocol.run_arm(out,arm,SEEDS['learner']+world*1024,
                                    train,test,worker_limits)
    check(set(results)==set(names(arm)))
    meta.update(world=world, arm=arm, inputs=digest, predictions={})
    for name,raw in results.items():
        check(len(raw)==len(test)*protocol.PACK.size)
        write(result_path(out,world,name),raw)
        meta['predictions'][name]=sha(raw)
    return meta


def checked_rows(out, world, records):
    train,test = episodes.build(world,SEEDS['training'],SEEDS['audit_order'])
    digest = input_digest(train,test)
    preds = {}
    active = 0
    for arm, meta in zip(protocol.TRAINED,records):
        check((meta['world'],meta['arm'],meta['inputs'])==(world,arm,digest))
        for name in names(arm):
            data=result_path(out,world,name).read_bytes()
            check(sha(data)==meta['predictions'][name])
            if name=='full':
                active=sum(struct.unpack_from('<I',data,j*protocol.PACK.size+12)[0]
                           for j,t in enumerate(test) if t.novel)
            preds[name]=protocol.unpack(data)
    check(set(preds)==set(score.ARMS))
    return test,preds,active


def summarize(out, lock_digest):
    check(sha((out/'locked.json').read_bytes())==lock_digest)
    lock=get(out/'locked.json')
    rec=lock['records']
    arms=protocol.TRAINED
    check(len(rec)==16*len(arms))
    active=[]
    def rows():
        for w in range(16):
            t,p,a=checked_rows(out,w,rec[w*len(arms):(w+1)*len(arms)])
            active.append(a)
            yield t,p
    stats=score.aggregate(rows())
    costs={}
    for arm in arms:
        group=[m for m in rec if m['arm']==arm]
        fit_ns=sum(m['fit_ns'] for m in group)
        costs[arm] = dict(total_ms=sum(m['total_ns'] for m in group)//1_000_000,
                          fit_ms=fit_ns//1_000_000,
                          train_bytes_per_sec=16*3584*(protocol.GAP+13)*SEC//fit_ns,
                          peak_worker_kib=max(m['peak_kib'] for m in group),
                          predict_ns_per_read=sum(m['predict_ns'] for m in group)
                          // (16*576*len(names(arm))),
                          stats={k:sum(m['stats'][k] for m in group)
                                 for k in group[0]['stats']})
    saved=10*costs['full']['stats']['bytes']<=9*costs['unmerged']['stats']['bytes']
    g=stats['gates']
    g['walk']=bool(sum(active) and g['walk_numeric'])
    g['merge']=saved and g['merge_accuracy']
    stats.update(costs=costs,primary_walk_reads=sum(active),peak_kib=peak_kib(),
                 environment=lock['environment'], prediction_lock=lock_digest,
                 seeds=SEEDS, elapsed_ms=elapsed(), smoke=lock['smoke'])
    summary = ('insufficient pairs' if not g['pair_coverage'] else
               'yes' if g['compounding'] and g['channels'] else 'no')
    report=[
        '# 168B · Can a learned class become an input to another discovery?', '',
        f'**Joint result for §8B — {summary}.** The role maps use equality of normalized '
        'response rows. The trace and cut tests ask whether later probes used those maps.',
        '',score.report(stats),
        '## Cost and other mechanisms','',
        'The separate storage criterion was **'+('met' if g['merge'] else 'missed')+
        '**. The walk criterion was **'+('met' if g['walk'] else 'missed')+
        f"**. The primary used a walked forecast on {sum(active)} of 1,536 novel cases.",'',
        '| Arm | Graph bytes across worlds | Proposals | Merged spellings | '
        'Fit ms | Input bytes/s | Prediction ns/read | Peak KiB | Total ms |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name,c in costs.items():
        s=c['stats']
        report.append('| '+' | '.join(map(str,[name.replace('_',' '),s.get('bytes','n/a'),
            s.get('proposals','n/a'),s.get('merged','n/a'),c['fit_ms'],c['train_bytes_per_sec'],
            c['predict_ns_per_read'],c['peak_worker_kib'],c['total_ms']]))+' |')
    fs=costs['full']['stats']
    report.extend(['','## How the full graph grew','',
        'Totals over 16 fresh models by publication order. A witness is an observed contrast '
        'whose every one-field deletion has support for the opposite reading. Fan-out counts '
        'later definitions that directly use the map, excluding its own probe. Depth zero '
        'means the root alone was retained. No retirement in this test.', '',
        '| Publication | Added bytes | Witnesses | Total fan-out | Mean depth |',
        '|---|---:|---:|---:|---:|'])
    for i in range(7):
        report.append(f"| {i+1} | {fs[f'added_{i}']} | {fs[f'witness_{i}']} | "
                      f"{fs[f'fanout_{i}']} | {fs[f'depth_{i}']}/16 |")
    env=lock['environment']
    report.extend(['','Stored bytes include live registers, root laws and table vector capacities. '
        'They exclude temporary discovery buffers and allocator metadata. Process peaks below '
        'cover temporary work. Timings include the pipe. Input rate counts the expanded ramp. '
        'The three cuts use the fitted full model. '
        'The existing stream arm learns every byte, including filler. The scoped learners fit '
        'only response bytes and carry observations across the same delay.', '',
        'All frozen decisions were reproduced in reverse order. The new arms also renamed role IDs. '
        'The 10 GiB worker ceiling was enforced. This run does not test §8C, natural sensors '
        'or learning near saturation.', '',
        f"CPU only. Peak parent {stats['peak_kib']['parent']} KiB and maximum child "
        f"{stats['peak_kib']['child']} KiB including compilation. Elapsed {stats['elapsed_ms']} ms.",
        f"Linux {env['machine']}, Python {env['python']}, g++ {env['compiler']}. "
        f"Smoke projected {lock['smoke']['projected_total_ms']} ms including its reserve.",
        '',f"Implementation `{env['commit']}` and prediction lock `{lock_digest}`.",''])
    report=('\n'.join(report)).encode()
    payload=encoded(stats)
    check(len(report)<65536 and len(report)+len(payload)<1<<20)
    check_limits(out)
    write(out/'metrics.json',payload)
    write(out/'report.md',report)

def main():
    global STAGE, PREVIOUS_MS
    args=argparse.ArgumentParser()
    args.add_argument('--commit',required=True)
    args.add_argument('--out',type=Path,required=True)
    args.add_argument('--resume',action='store_true',help='Only under a separate explicit authorization')
    cfg=args.parse_args()
    out=cfg.out
    check(out==OUT and not Path('runs').is_symlink() and not out.is_symlink())
    check(HERE==Path('binary/world/compound').resolve())
    git=lambda *a:subprocess.check_output(['git',*a],text=True).strip()
    check(git('rev-parse','HEAD')==cfg.commit and len(cfg.commit)==40)
    check(not git('status','--porcelain','--untracked-files=all','--','binary/world','binary/context'))
    os.umask(0o077)
    signal.signal(signal.SIGALRM,timeout)
    env=dict(commit=cfg.commit,python=sys.version.split()[0],
             compiler=subprocess.check_output(['g++','-dumpfullversion'],text=True).strip(),
             machine=os.uname().machine)
    check(sys.platform=='linux' and sys.version_info>=(3,10))
    resource.setrlimit(resource.RLIMIT_AS,(2*GIB,10*GIB))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    progress=out/'progress.json'
    deadline(1100)
    if cfg.resume:
        check(out.is_dir() and not (out/'locked.json').exists() and not (out/'failed').exists())
        lock=get(progress)
        check(lock['environment']==env and lock['seeds']==SEEDS)
        # Charge a full interrupted unit in addition to all completed work.
        PREVIOUS_MS=lock['elapsed_ms']+1_100_000
        deadline(1100)
    else:
        out.mkdir(parents=True,exist_ok=False)
        STAGE='fixtures'
        compile_and_test(out)
        check_limits(out)
        STAGE='training smoke'
        smoke(out)
        lock=dict(environment=env,seeds=SEEDS,smoke=get(out/'smoke.json'),records=[],
                  elapsed_ms=elapsed(),
                  binaries={n:sha((out/n).read_bytes()) for n in ('worker','legacy')})
        write(progress,encoded(lock))
    for name,code in lock['binaries'].items():
        check(sha((out/name).read_bytes())==code)
    for world in range(16):
        STAGE='private input checks'
        train,test=episodes.build(world,SEEDS['training'],SEEDS['audit_order'])
        digest=input_digest(train,test)
        for j,arm in enumerate(protocol.TRAINED):
            deadline(1100)
            STAGE='frozen comparisons'
            idx=world*len(protocol.TRAINED)+j
            if idx<len(lock['records']):
                m=lock['records'][idx]
                check((m['world'],m['arm'],m['inputs'])==(world,arm,digest))
                for n in names(arm):
                    check(sha(result_path(out,world,n).read_bytes())==m['predictions'][n])
                continue
            check(idx==len(lock['records']))
            meta=one_arm(out,world,arm,train,test,digest)
            lock['records'].append(meta)
            check_limits(out)
            lock['elapsed_ms']=elapsed()
            write(progress,encoded(lock))
        print('Completed world',world+1,'of 16. Elapsed seconds',elapsed()//1000,flush=True)
        # Compare complete worlds so the stream arm is always represented.
        used=elapsed()-lock['smoke']['elapsed_ms']
        check(lock['smoke']['elapsed_ms']+used*16//(world+1) < WALL*1000)
        # No access to test scores until every arm and prediction file is pinned.
    STAGE='sealing'
    deadline(1100)
    payload=encoded(lock)
    write(out/'locked.json',payload)
    digest=sha(payload)
    print('Frozen prediction lock',digest,flush=True)
    STAGE='scoring'
    summarize(out,digest)
    signal.alarm(0)
    print('Complete. Review only metrics.json and report.md for publication.',flush=True)


if __name__=='__main__':
    try:
        main()
    except Exception as err:
        signal.alarm(0)
        if STAGE!='initialization' and OUT.is_dir() and not OUT.is_symlink():
            (OUT/'failed').touch()
        print('Stopped at',STAGE,type(err).__name__,flush=True)
        sys.exit(1)
