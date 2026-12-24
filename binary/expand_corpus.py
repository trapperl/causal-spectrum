"""085. Freeze the old Markdown split, add project prose, then project Python."""
from hashlib import sha1, sha256
import json
from pathlib import Path, PurePosixPath

import frontier_confidence as earlier
import lag_text
import scale_text
import shared_run
from shared_audit import _check


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT/'binary'/'expand_sources.json'
# Cumulative training files for original, prose and mixed, then two test file counts.
SIZES = dict(smoke=(16,24,48,4,4), pilot=(20,33,55,8,6), full=(294,419,1577,24,22))
LEVELS = ('original','prose','mixed')
SETS = ('reports','transfer')


def manifest():
    _check(not MANIFEST.is_symlink(),'linked source manifest')
    meta = json.loads(MANIFEST.read_bytes())
    _check(set(meta)=={'prose','reports','code'},'source groups')
    all_names = set()
    for key,n in [('prose',125),('code',1158),('reports',24)]:
        names = meta[key]['files']
        _check(len(names)==n and names==sorted(set(names)) and not all_names.intersection(names),
               'distinct source paths')
        for name in names:
            path = PurePosixPath(name)
            _check(not path.is_absolute() and '..' not in path.parts and str(path)==name
                   and path.suffix==('.py' if key=='code' else '.md'),'source path')
            if path.parts[0] in ('requests','results'):
                num = int(path.parts[1][:3])
                _check((key=='reports' and 61<=num<=84 and path.name=='report.md')
                       or (key=='prose' and 2<=num<=60),'chronological split')
            elif key=='code':
                _check(path.parts[0] in ('binary','research','jepa'),'source tree')
            else:
                _check(key=='prose' and (len(path.parts)==1 or path.parts[0]=='docs'),'prose')
        all_names.update(names)
    return meta


def _read(group):
    """Check immutable Git blob IDs, preserving file boundaries. Never execute sources."""
    records, docs = [], {}
    for name in group['files']:
        parts = PurePosixPath(name).parts
        path = ROOT
        for part in parts:
            path = path/part
            _check(not path.is_symlink(),'linked path')
        _check(path.is_file() and 256 < path.stat().st_size <= 250000,'source size')
        raw = path.read_bytes()
        h = sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
        records.append([name,len(raw),h])
        docs[name] = raw
    _check(shared_run.digest(records)==group['digest'] and
           sum(len(b)-256 for b in docs.values())==group['targets'],'source digest')
    return docs


def filenames(stage):
    i,p,m,r,t = SIZES[stage]
    if stage=='full':
        return {'reports':manifest()['reports']['files'],'transfer':list(earlier.FRESH)}
    names = lag_text._split('full')[1]['train_files']
    return dict(reports=names[m:m+r],transfer=names[m+r:m+r+t])


def training(stage):
    i,p,m,_,_ = SIZES[stage]
    if stage=='full':
        first,extra,plan = scale_text._plan('full')
        original = [*lag_text._read(first,plan[0][0]).values(),
                    *scale_text._extra(extra,plan[1][0]).values()]
        meta = manifest()
        docs = original+list(_read(meta['prose']).values())+list(_read(meta['code']).values())
        _check(len(original)==i,'old split')
    else:
        index,split = lag_text._split('full')
        docs = list(lag_text._read(index,split['train_files'][:m]).values())
    _check(len(docs)==m and len({sha256(d).digest() for d in docs})==m,'training files')
    return dict(original=docs[:i],prose=docs[:p],mixed=docs)


def evaluation(stage, train):
    names = filenames(stage)
    if stage=='full':
        data = dict(reports=_read(manifest()['reports']),transfer=earlier._new_docs())
    else:
        index = lag_text._split('full')[0]
        data = {k:lag_text._read(index,v) for k,v in names.items()}
    docs = train+[d for part in data.values() for d in part.values()]
    _check({k:list(v) for k,v in data.items()}==names and
           len({sha256(d).digest() for d in docs})==len(docs),'evaluation split')
    return data


def novel(train, evaluation):
    """Post-fit diagnostic. Is the 32-byte span ending at the target absent in all training?"""
    unseen = {d[i-31:i+1] for part in evaluation.values() for d in part.values()
              for i in range(256,len(d))}
    for d in train:
        unseen.difference_update(d[i-31:i+1] for i in range(31,len(d)))
    return unseen
