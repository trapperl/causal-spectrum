"""073–075. Run one frozen byte study and audit its saved record separately."""
import argparse
from base64 import b64decode
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import signal
from time import perf_counter_ns

import numpy as np

import lag_core
import lag_digits
import lag_sand
import lag_text
import shared_run as base


TASKS = {'073': lag_digits, '074': lag_text, '075': lag_sand}
ROOT = Path(__file__).resolve().parent
REF = ROOT/'lag-results'/'cpu.json'
VRAM = 8 * 2**30


def seed_for(study, stage):
    full = (100+int(study))*100000
    return {'full': full, 'smoke': full-200, 'pilot': 15160000+int(study)}[stage]


def suite_hash():
    files = [*ROOT.glob('lag_*.py'), *ROOT.glob('test_lag_*.py'), REF]
    data = {p.name: sha256(p.read_bytes()).hexdigest() for p in files}
    data['shared_suite'] = base.suite_hash()
    return base.digest(data)


def identity(commit, device):
    info = base.platform_info(device)
    if device == 'cuda':
        import torch
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1., VRAM/total), device=0)
    return dict(commit=commit, suite=suite_hash(), versions=info)


def fingerprint(r):
    # Compare integer outcomes across machines. The review hashes the whole record too.
    tables = {name: {k:v for k, v in data.items() if k not in ('fit_ns','predict_ns')}
              for name, data in r['models'].items()}
    sample = r['result']
    return base.digest(dict(study=r['study'], stage=r['stage'], seed=r['seed'],
                            train=sample['train'], test=sample['test'], models=tables,
                            selection=r['selection']))


def projection(r):
    # Discovery is a fixed-size search in text and sand. Estimate it separately
    # so that more test boards do not multiply the time to search training rows.
    study = r['study']
    repeats = 8 if study == '073' else 1
    ratio = {'073': 10, '074': 21, '075': 32}[study]
    extra = 0
    if study == '073':
        for name in ('learned', 'random'):
            meta = r['models'][name]
            extra += 7*(sum(meta['fit_ns'].values())+sum(meta['predict_ns'].values()))
    estimate = repeats*r['search_ns'] + ratio*(r['duration_ns']-r['search_ns']+extra)
    return math.ceil(30 + 1.5*estimate/1e9)


def run(study, stage, device):
    ex = lag_core.Experiment(device)
    seed = seed_for(study, stage)
    energy = base.energy_counter(device)
    before = energy()
    start = perf_counter_ns()
    result = TASKS[study].run(stage, seed, ex.fit, ex.select)
    cost = perf_counter_ns() - start
    after = energy()
    mj = after-before if None not in (before, after) and after > before else None
    row = dict(study=study, stage=stage, seed=seed, duration_ns=cost, search_ns=ex.search_ns,
               board_energy_mj=mj, host_peak_bytes=base.host_peak(), result=result,
               models=ex.records, selection=ex.selections)
    if device == 'cuda':
        import torch
        row['cuda_reserved_peak_bytes'] = torch.cuda.max_memory_reserved()
    row['fixture'] = fingerprint(row)
    if stage == 'smoke':
        row['estimated_full_seconds'] = projection(row)
        row['test_rows_per_second'] = result['test']*1e9/cost
    return row


def _check(ok, field):
    if not ok:
        raise ValueError('Invalid '+field)


def verify_selection(study, stage, seed, sample, log):
    if study == '073':
        # Reconstruct candidate pools without seeing a single image.
        pools = np.random.default_rng([seed, 7301])
        selected = []
        entries = iter(log)
        _check(len(log) == lag_digits.PASSES[stage]*16, 'selector pass count')
        for _ in range(lag_digits.PASSES[stage]):
            for pool in pools.permutation(784).reshape(16, 49):
                row = next(entries)
                ids = row['selected']
                _check(row['seed'] == seed+len(selected)+1 and row['rows']==sample['train']
                       and row['candidates']==49 and len(set(ids))==len(ids)==14
                       and min(ids)>=0 and max(ids)<49, 'digit search')
                selected.append(pool[ids].tolist())
        _check(selected == sample['learned_columns'], 'digit column replay')
        return
    _check(len(log)==1 and log[0]['seed']==seed, 'selector seed')
    row = log[0]
    ids = row['selected']
    _check(len(set(ids))==len(ids) and min(ids)>=0 and max(ids)<row['candidates'], 'unique positions')
    if study == '074':
        _check(row['rows']==sample['train'] and row['candidates']==256 and len(ids)==6 and
               [i+1 for i in ids]==sample['lags']['learned'], 'document lags')
    else:
        _check(row['rows']==8192 and row['candidates']==257 and len(ids)==10
               and ids==sample['offsets'], 'world offsets')


def verify(r, study, stage, expected):
    from lag_audit import verify as audit
    result, models = r['result'], r['models']
    gpu = expected['versions']['device']=='cuda'
    _check(r['study']==study and r['stage']==stage and r['identity']==expected and
           r['seed']==seed_for(study, stage) and 0<r['host_peak_bytes']<base.HOST_LIMIT
           and 0<r['search_ns']<r['duration_ns'] and r['fixture']==fingerprint(r)
           and (not gpu or 0<r['cuda_reserved_peak_bytes']<=VRAM), 'record or resources')
    _check(set(models)=={'learned','hand','random'} | ({'blind'} if study=='075' else set()),
           'model names')
    for name, data in models.items():
        rows = result['test'] * (2 if study=='073' else 1)
        if study=='074' and name=='learned':
            rows += result['generation']['length']
        targets, cols, layout = data['target_bytes'], data['input_columns'], data['model']
        _check(data['train']==result['train'] and data['score_rows']==rows and
               data['vote_entries']==rows*len(targets) and len(targets)==layout['classes']
               and sorted(set(targets))==targets and 0<=min(targets)<=max(targets)<256
               and len(cols)==layout['columns'] and sorted(set(cols))==cols and
               0<=min(cols)<=max(cols)<data['input_width'] and
               data['stored_bytes']==layout['parameter_bytes']+2*len(cols)+len(targets),
               'row counts or layout')
        for key in ('fit_ns','predict_ns'):
            _check(set(data[key])==({'cpu','cuda'} if gpu else {'cpu'}) and min(data[key].values())>0,
                   'device timings')
    verify_selection(study, stage, r['seed'], result, r['selection'])
    if stage=='smoke':
        _check(r['fixture']==json.loads(REF.read_bytes())[study] and
               r['estimated_full_seconds']==projection(r), 'smoke fixture or time estimate')
    audit(study, stage, result)


def label_check(result):
    """Read the official-score error masks only after the audit. No changes to any labels."""
    # Cleanlab/label-errors, mturk/mnist_mturk.json, git blob 308d66164733491e24f3ce32f30255dcfedfb493.
    # Original digit received fewer than three of five votes among the 100 reviewed examples.
    groups = dict(alternative=[947,1621,1901,2462,2597,3558,5937,6651,6783,9729],
                  neither=[2654,3520,9679], split=[2130,8527])
    overlaps = {}
    for name, stats in result['methods'].items():
        bits = np.frombuffer(b64decode(stats['error_bits_le_base64'], validate=True), np.uint8)
        mask = np.unpackbits(bits, bitorder='little')
        _check(len(mask)==10000 and int(mask.sum())==10000-stats['correct'], 'MNIST mask')
        overlaps[name] = {k:[i for i in ids if mask[i]] for k,ids in groups.items()}
    return dict(reviewed_ids=groups, official_disagreements=overlaps)


def review(study, smoke, summary, expected):
    verify(smoke, study, 'smoke', expected)
    verify(summary, study, 'full', expected)
    _check(summary['smoke_sha256']==base.digest(smoke) and
           smoke['estimated_full_seconds']<=base.MAX_ESTIMATE, 'smoke linkage')
    out = dict(study=study, identity=expected, smoke_sha256=base.digest(smoke),
               summary_sha256=base.digest(summary), decision=summary['result']['decision'],
               active_votes_checked=sum(m['vote_entries'] for m in summary['models'].values()))
    if study=='073':
        out['label_check'] = label_check(summary['result'])
    return out


def execute(study, stage, out, commit, device):
    if device=='cpu' and stage not in ('smoke','pilot'):
        raise ValueError('CPU-only development stages are smoke and pilot')
    if device=='cuda' and (stage=='pilot' or not re.fullmatch('[0-9a-f]{40}',commit)):
        raise ValueError('Use the pinned commit and smoke, full or review')
    folder = base.folder_for(out)
    if stage in ('smoke','pilot'):
        folder.mkdir(parents=True, exist_ok=False)
    elif not folder.is_dir():
        raise ValueError('Missing smoke folder')
    info = identity(commit, device)
    if stage in ('full','review'):
        smoke = json.loads((folder/'smoke.json').read_bytes())
        verify(smoke, study, 'smoke', info)
        _check(smoke['estimated_full_seconds']<=base.MAX_ESTIMATE, 'projected runtime')
        if stage=='review':
            record = review(study, smoke, json.loads((folder/'summary.json').read_bytes()), info)
            base.save(folder/'review.json', record)
            print(json.dumps(record))
            return
        if (folder/'summary.json').exists():
            raise FileExistsError('Existing result')
        (folder/'started').touch(exist_ok=False)
    record = run(study, stage, device)
    record['identity'] = info
    if stage=='full':
        record['smoke_sha256'] = base.digest(smoke)
    verify(record, study, stage, info)
    name = 'summary' if stage=='full' else stage
    base.save(folder/(name+'.json'), record)
    print(study, stage, 'suite', info['suite'], 'fixture', record['fixture'],
          'seconds', record['duration_ns']/1e9, 'estimate', record.get('estimated_full_seconds'),
          'decision', record['result']['decision'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study', choices=TASKS, required=True)
    p.add_argument('--stage', choices=('smoke','pilot','full','review'), required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--commit', default='development')
    p.add_argument('--device', choices=('cpu','cuda'), default='cuda')
    args = p.parse_args()
    signal.signal(signal.SIGALRM, base.expired)
    signal.alarm(480)
    execute(**vars(args))
