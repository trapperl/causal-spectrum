"""CPU studies from 101 onward. Hash the sources that matter before fitting."""
import argparse
from hashlib import sha256
from importlib import import_module
import json
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import extend_run
import shared_run as base

HERE = Path(__file__).resolve().parent


def identity(study):
    sources = ['reach_branch','reach_control','reach_prune','reach_audit','reach_run',
               'scope_run','scope_core','scope_'+study]
    paths = [HERE/(name+'.py') for name in sources]
    return dict(previous=extend_run.suite_hash(),
                files={p.name:sha256(p.read_bytes()).hexdigest() for p in paths})


def seed(number,pilot):
    return 15400000+number if pilot else (100+number)*100000


def audit(record,number,study):
    r = record['result']
    if (record['study']!=number or record['module']!=study or record['code']!=identity(study)
            or record['backend']['device']!='cpu' or record['sha256']!=base.digest(r)
            or type(r['decision']['passed']) is not bool or type(r['pilot']) is not bool
            or r['seed']!=seed(number,r['pilot']) or min(record['cpu_ns'],record['wall_ns'])<=0
            or not 0<record['peak_host_bytes']<base.HOST_LIMIT):
        raise ValueError('CPU record mismatch')
    import_module('scope_'+study).verify(r)


def execute(folder,pilot=False,check=False):
    num,study = folder.name.split('-',1)
    number = int(num)
    if not study.isalpha() or not study.islower() or number<101:
        raise ValueError('Use NNN-name as directory')
    dest = folder/('pilot.json' if pilot else 'summary.json')
    if not check:
        if dest.exists():
            raise FileExistsError(dest)
        ex = import_module('scope_'+study)
        code = identity(study)
        s = seed(number,pilot)
        print(number,s,'source digest',base.digest(code),flush=True)
        wall,cpu = perf_counter_ns(),process_time_ns()
        result = ex.run(s,pilot=pilot)
        row = dict(study=number,module=study,code=code,wall_ns=perf_counter_ns()-wall,
                   cpu_ns=process_time_ns()-cpu,peak_host_bytes=base.host_peak(),
                   backend=base.platform_info('cpu'),result=result,sha256=base.digest(result))
        folder.mkdir(exist_ok=True,parents=True)
        with dest.open('x') as fp:
            fp.write(json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')
    saved = json.loads(dest.read_text())
    if saved['result']['pilot']!=pilot:
        raise ValueError('Unexpected stage')
    audit(saved,number,study)
    print(number,'verified',round(saved['wall_ns']/1e9,2),'s',saved['result']['decision'])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--audit',action='store_true')
    args = p.parse_args()
    execute(args.folder,args.pilot,args.audit)
