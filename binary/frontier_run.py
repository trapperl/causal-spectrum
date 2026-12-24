"""083–084. Verified confidence and continuously active hidden-material studies."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import signal
from time import perf_counter_ns

import lag_core
import lag_run as previous
import frontier_confidence
import frontier_flow
import next_run
import shared_run as base


TASKS = {'083': frontier_confidence, '084': frontier_flow}
ROOT = Path(__file__).resolve().parent
REF = ROOT/'frontier-results'/'cpu.json'
# Ratios of full to smoke work for selector, fit, prediction and other computation.
# 084 compiles 177,147 keys in both stages and predicts 73,728 or 294,912 probe cells.
# Its remaining work includes the 16-fold increase in rollout cells.
RATIOS = {'083': (1, 18, 10, 18), '084': (1, 8, 2, 16)}
MAX_ESTIMATE = 600
STAGE_TIMEOUT = 690


def expired(*_):
    raise TimeoutError(f'Stage exceeded {STAGE_TIMEOUT} seconds')


def seed_for(study, stage):
    full = (100 + int(study))*100000
    return {'full': full, 'smoke': full-200, 'pilot': 15190000+int(study)}[stage]


def suite_hash():
    files = [*ROOT.glob('frontier_*.py'), *ROOT.glob('test_frontier_*.py'), REF]
    return base.digest(dict(files={f.name: sha256(f.read_bytes()).hexdigest() for f in files},
                            previous_suite=next_run.suite_hash()))


def identity(commit, device):
    info = previous.identity(commit, device)
    info['suite'] = suite_hash()
    return info


def projection(row):
    select, fit, predict, other = RATIOS[row['study']]
    fit_ns, predict_ns = [sum(sum(m[k].values()) for m in row['models'].values())
                          for k in ('fit_ns', 'predict_ns')]
    search = row['search_ns']
    extra = row['duration_ns'] - search - fit_ns - predict_ns
    if extra < 0:
        raise ValueError('Overlapping timings')
    ns = select*search + fit*fit_ns + predict*predict_ns + other*extra
    return math.ceil(30 + 1.5*ns/1e9)


def fingerprint(row):
    # Bind the learned tables and votes to comparable task outputs across devices.
    keys = (('evidence_sha256',) if row['study']=='083' else
            ('forecast_sha256', 'truth_sha256', 'memory', 'choices', 'rule_sha256'))
    extra = {k: row['result'][k] for k in keys}
    return base.digest(dict(model=previous.fingerprint(row), extra=extra))


def run(study, stage, device):
    ex = lag_core.Experiment(device)
    seed = seed_for(study, stage)
    meter = base.energy_counter(device)
    before = meter()
    start = perf_counter_ns()
    result = TASKS[study].run(stage, seed, ex)
    duration = perf_counter_ns()-start
    after = meter()
    energy = after-before if None not in (before, after) and after > before else None
    row = dict(study=study, stage=stage, seed=seed, duration_ns=duration,
               board_energy_mj=energy, host_peak_bytes=base.host_peak(), result=result,
               models=ex.records, search_ns=ex.search_ns, selection=ex.selections)
    if device == 'cuda':
        import torch
        row['cuda_reserved_peak_bytes'] = torch.cuda.max_memory_reserved()
    row['fixture'] = fingerprint(row)
    if stage == 'smoke':
        row['estimated_full_seconds'] = projection(row)
        row['test_rows_per_second'] = result['test']*1e9/duration
    return row


def _check(ok, reason):
    if not ok:
        raise ValueError('Invalid '+reason)


def verify(row, study, stage, expected):
    gpu = expected['versions']['device'] == 'cuda'
    _check(row['study']==study and row['stage']==stage and row['identity']==expected
           and row['seed']==seed_for(study, stage) and row['fixture']==fingerprint(row)
           and 0 < row['host_peak_bytes'] < base.HOST_LIMIT
           and (not gpu or 0 < row['cuda_reserved_peak_bytes'] <= previous.VRAM)
           and 0 <= row['search_ns'] < row['duration_ns'] and
           (row['search_ns']==0) == (study=='083') and
           bool(row['selection']) == (study=='084'), 'identity, timing, memory or fingerprint')
    for m in row['models'].values():
        for k in ('fit_ns', 'predict_ns'):
            _check(m[k].keys() == ({'cpu','cuda'} if gpu else {'cpu'}) and
                   min(m[k].values()) > 0, 'timings')
        layout = m['model']
        _check(m['stored_bytes'] > layout['parameter_bytes'] > 0 and
               m['score_rows']*layout['classes']==m['vote_entries'] and
               all(re.fullmatch('[a-f0-9]{64}', h) for h in (m['votes_sha256'], layout['sha256'])),
               'model layout')
    if stage == 'smoke':
        _check(row['estimated_full_seconds']==projection(row) and
               json.loads(REF.read_bytes())[study]==row['fixture'], 'smoke projection or fixture')
    TASKS[study].verify(stage, row['seed'], row['result'], row['models'], row['selection'])


def check_smoke(study, smoke, expected):
    verify(smoke, study, 'smoke', expected)
    _check(smoke['estimated_full_seconds'] <= MAX_ESTIMATE, 'time estimate')


def review(study, smoke, summary, expected):
    check_smoke(study, smoke, expected)
    verify(summary, study, 'full', expected)
    _check(summary['smoke_sha256']==base.digest(smoke), 'smoke linkage')
    return dict(study=study, identity=expected, smoke_sha256=base.digest(smoke),
                summary_sha256=base.digest(summary), decision=summary['result']['decision'],
                active_votes_checked=sum(m['vote_entries'] for m in summary['models'].values()))


def execute(study, stage, device, out, commit):
    if device=='cpu' and stage not in ('smoke','pilot'):
        raise ValueError('CPU-only development stages are smoke and pilot')
    if device=='cuda' and (stage=='pilot' or not re.fullmatch('[0-9a-f]{40}', commit)):
        raise ValueError('CUDA requires the pinned commit with smoke, full or review')
    folder = base.folder_for(out)
    if stage in ('smoke','pilot'):
        folder.mkdir(parents=True, exist_ok=False)
    elif not folder.is_dir():
        raise ValueError('Missing smoke folder')
    expected = identity(commit, device)
    if stage in ('full','review'):
        smoke = json.loads((folder/'smoke.json').read_bytes())
        if stage=='review':
            record = review(study, smoke, json.loads((folder/'summary.json').read_bytes()), expected)
            base.save(folder/'review.json', record)
            print(json.dumps(record))
            return
        check_smoke(study, smoke, expected)
        if (folder/'summary.json').exists():
            raise FileExistsError('Existing result')
        (folder/'started').touch(exist_ok=False)
    row = run(study, stage, device)
    row['identity'] = expected
    if stage=='full':
        row['smoke_sha256'] = base.digest(smoke)
    verify(row, study, stage, expected)
    base.save(folder/(('summary' if stage=='full' else stage)+'.json'), row)
    print(study, stage, 'suite', expected['suite'], 'fixture', row['fixture'],
          'seconds', row['duration_ns']/1e9, 'estimate', row.get('estimated_full_seconds'),
          'decision', row['result']['decision'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study', choices=TASKS, required=True)
    p.add_argument('--stage', choices=('smoke','pilot','full','review'), required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--commit', default='development')
    p.add_argument('--device', choices=('cpu','cuda'), default='cuda')
    signal.signal(signal.SIGALRM, expired)
    signal.alarm(STAGE_TIMEOUT)
    execute(**vars(p.parse_args()))
