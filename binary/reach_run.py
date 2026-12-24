"""One CPU experiment per invocation. Includes a read-only audit of published data."""
import argparse
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
from time import perf_counter_ns,process_time_ns

import extend_run
import shared_run as base


STUDIES = {96:'field',97:'prune',98:'blind',99:'branch',100:'control'}
HERE = Path(__file__).resolve().parent


def identity(n):
    # Pin the existing 095 suite and the actual new source files for this study.
    sources = ['run',STUDIES[n]]
    if n==100:
        sources.append('branch')
    files = {f'reach_{s}.py':sha256((HERE/f'reach_{s}.py').read_bytes()).hexdigest()
             for s in sources}
    return dict(previous=extend_run.suite_hash(),files=files)


def check(row):
    n = row['study']
    r = row['result']
    if (not r['decision'] or type(r['decision']['passed']) is not bool
            or row['code']!=identity(n) or row['backend']['device']!='cpu'
            or row['sha256']!=base.digest(r) or row['wall_ns']<=0 or row['cpu_ns']<=0
            or not 0<row['peak_host_bytes']<base.HOST_LIMIT or type(r['pilot']) is not bool
            or r['seed']!=(15300000+n if r['pilot'] else (100+n)*100000)):
        raise ValueError('Unexpected CPU record')
    import_module('reach_'+STUDIES[n]).verify(r)


def execute(n,pilot,out):
    if out.exists():
        raise FileExistsError(out)
    ex = import_module('reach_'+STUDIES[n])
    code = identity(n)
    seed = 15300000+n if pilot else (100+n)*100000
    print(n,seed,'source fingerprint',base.digest(code),flush=True)
    wall,cpu = perf_counter_ns(),process_time_ns()
    result = ex.run(seed,pilot=pilot)
    row = dict(study=n,code=code,wall_ns=perf_counter_ns()-wall,cpu_ns=process_time_ns()-cpu,
               peak_host_bytes=base.host_peak(),backend=base.platform_info('cpu'),
               result=result,sha256=base.digest(result))
    check(row)
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x') as f:
        f.write(json.dumps(row,sort_keys=True,allow_nan=False)+'\n')
    return row


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('study',type=int,choices=STUDIES)
    parser.add_argument('file',type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--pilot',action='store_true')
    mode.add_argument('--audit',action='store_true')
    args = parser.parse_args()
    if args.audit:
        record = json.loads(args.file.read_text())
        if record['study']!=args.study:
            raise ValueError('Wrong study')
    else:
        record = execute(args.study,args.pilot,args.file)
    check(json.loads(args.file.read_text()))
    print(args.study,'verified',record['wall_ns']/1e9,'s',record['result']['decision'])
