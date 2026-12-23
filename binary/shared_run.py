"""070–072. CPU development and one-shot RTX 4090 studies with exact cross-checks."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import re
import resource
import signal
from time import perf_counter_ns

import numpy as np

import shared_digits
import shared_letters
import shared_sand
import shared_tables


ROOT = Path(__file__).resolve().parent
RUNS = ROOT.parent/'runs'
REF = ROOT/'shared-results'/'cpu.json'
TASKS = {'070': shared_digits, '071': shared_letters, '072': shared_sand}
SEEDS = {'070': 16900000, '071': 17000000, '072': 17100000}
# Largest approximate ratio of full to smoke rows in training or scoring.
RATIO = {'070': 94, '071': 28, '072': 171}
CUDA_LIMIT = 4 * 2**30
HOST_LIMIT = 12 * 2**30
MAX_ESTIMATE = 360


def seed_for(study, stage):
    return {'smoke': SEEDS[study]-200, 'pilot': 15150000+int(study),
            'full': SEEDS[study]}[stage]


def encode(obj):
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(',', ':')).encode()


def digest(obj):
    return sha256(encode(obj)).hexdigest()


def suite_hash():
    paths = sorted([*ROOT.glob('shared_*.py'), *ROOT.glob('test_shared_*.py'),
                    ROOT/'shared_text.json', REF])
    return digest({p.name: sha256(p.read_bytes()).hexdigest() for p in paths})


def host_peak():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024  # Linux
    if peak >= HOST_LIMIT:
        raise MemoryError('CPU memory guard')
    return peak


def platform_info(device):
    info = dict(python=platform.python_version(), numpy=np.__version__, device=device)
    if device == 'cuda':
        import torch
        if not torch.cuda.is_available() or 'RTX 4090' not in torch.cuda.get_device_name():
            raise RuntimeError('RTX 4090 required')
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, CUDA_LIMIT/total), device=0)
        # Exclude lazy CUDA kernel loading from the tiny projection workload.
        tiny = np.array([[0, 1], [1, 0], [1, 1]], dtype=np.uint8)
        args = (tiny, tiny[:, 0], [(0,), (0, 1)], 2, 2)
        if not np.array_equal(shared_tables.fit(*args).scores(tiny),
                              shared_tables.fit(*args, device='cuda').scores(tiny)):
            raise ValueError('CUDA warm-up mismatch')
        torch.cuda.reset_peak_memory_stats()
        info.update(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                    cuda=str(torch.version.cuda))
    return info


def energy_counter(device):
    """Optional whole-board counter, only if NVML is already installed on a single-GPU host."""
    if device == 'cuda':
        try:
            import pynvml as nv
        except (ImportError, OSError):
            return lambda: None
        try:
            nv.nvmlInit()
            if nv.nvmlDeviceGetCount() == 1:
                handle = nv.nvmlDeviceGetHandleByIndex(0)
                def read():
                    try:
                        return int(nv.nvmlDeviceGetTotalEnergyConsumption(handle))
                    except (AttributeError, nv.NVMLError):
                        return None
                return read
        except (OSError, AttributeError, nv.NVMLError):
            pass
    return lambda: None


def timed(backend, func, *args, **kwargs):
    if backend == 'cuda':
        import torch
        torch.cuda.synchronize()
    start = perf_counter_ns()
    value = func(*args, **kwargs)
    if backend == 'cuda':
        torch.cuda.synchronize()
    return value, perf_counter_ns()-start


class Checked:
    def __init__(self, models, record):
        self.models = models
        self.record = record
        self.trace = sha256()

    def scores(self, x):
        reference = None
        for device, model in self.models.items():
            votes, ns = timed(device, model.scores, x)
            self.record['predict_ns'][device] += ns
            if reference is not None and not np.array_equal(reference, votes):
                raise ValueError('CPU and CUDA vote arrays differ')
            reference = votes
        if reference.dtype != np.int64 or reference.min() < 1:
            raise ValueError('Invalid integer scores')
        self.trace.update(reference.astype('<i8', copy=False).tobytes())
        self.record['votes_sha256'] = self.trace.hexdigest()
        self.record['score_rows'] += len(x)
        self.record['vote_entries'] += reference.size
        host_peak()
        return reference


class Experiment:
    def __init__(self, device):
        self.devices = ('cpu', 'cuda') if device == 'cuda' else ('cpu',)
        self.records = {}

    def fit(self, name, x, y, groups, alphabet, classes):
        if name in self.records:
            raise ValueError('A method may only be fitted once')
        models = {}
        r = dict(train=len(x), score_rows=0, vote_entries=0, fit_ns={}, predict_ns={})
        self.records[name] = r
        for device in self.devices:
            model, ns = timed(device, shared_tables.fit, x, y, groups, alphabet, classes,
                              device=device)
            description = model.describe()
            if models and description != r['model']:
                raise ValueError('CPU and CUDA fitted table bytes differ')
            r['model'] = description
            models[device] = model
            r['fit_ns'][device], r['predict_ns'][device] = ns, 0
            host_peak()
        return Checked(models, r)


def fixture(result, records):
    # All trained table bytes and all raw score bytes must agree exactly. Timing
    # and floating summaries are excluded so the check spans CPU platforms.
    return digest(dict(train=result['train'], test=result['test'],
                       models={k: {a: v[a] for a in ('model', 'vote_entries', 'votes_sha256')}
                               for k, v in records.items()}))


def projection(study, seconds):
    # Scale the entire smoke cost, including CPU cross-checks, and add fixed slack.
    return math.ceil(30 + 1.5 * RATIO[study] * seconds)


def run(study, stage, device):
    experiment = Experiment(device)
    seed = seed_for(study, stage)
    read = energy_counter(device)
    before = read()
    start = perf_counter_ns()
    result = TASKS[study].run(stage, seed, experiment.fit)
    duration = perf_counter_ns()-start
    after = read()
    energy = after-before if None not in (before, after) and after > before else None
    records = experiment.records
    payload = dict(study=study, stage=stage, seed=seed, result=result, models=records,
                   fixture=fixture(result, records), duration_ns=duration,
                   board_energy_mj=energy, host_peak_bytes=host_peak())
    if device == 'cuda':
        import torch
        peak = torch.cuda.max_memory_reserved()
        if not 0 < peak <= CUDA_LIMIT:
            raise MemoryError('CUDA memory guard')
        payload['cuda_reserved_peak_bytes'] = peak
    if stage == 'smoke':
        payload.update(estimated_full_seconds=projection(study, duration/1e9),
                       train_rows_per_second=result['train']*1e9/duration)
    return payload


def verify(record, study, stage, identity):
    from shared_audit import verify as audit
    result, methods = record['result'], record['models']
    gpu = identity['versions']['device'] == 'cuda'
    if (record['study'] != study or record['stage'] != stage or record['identity'] != identity
            or record['seed'] != seed_for(study, stage) or not 0 < record['host_peak_bytes'] < HOST_LIMIT
            or record['fixture'] != fixture(result, methods) or record['duration_ns'] <= 0
            or (gpu and not 0 < record['cuda_reserved_peak_bytes'] <= CUDA_LIMIT)):
        raise ValueError('Invalid run identity, profile, timing or digest')
    if set(methods) != {'joint', 'shuffled', 'single'} | ({'mirror'} if study == '072' else set()):
        raise ValueError('Incorrect set of models')
    for name, model in methods.items():
        rows = result['test']
        if study == '071' and name == 'joint':
            rows += result['generation']['length']
        if (model['train'] != result['train'] or model['score_rows'] != rows
                or model['vote_entries'] != rows*model['model']['classes']
                or model['model']['parameter_bytes'] <= 0):
            raise ValueError('Incorrect model size or row count')
        for key in ('fit_ns', 'predict_ns'):
            if (set(model[key]) != ({'cpu', 'cuda'} if gpu else {'cpu'})
                    or min(model[key].values()) <= 0):
                raise ValueError('Missing timing or comparison device')
    if stage == 'smoke':
        expected = json.loads(REF.read_bytes())[study]
        if (record['fixture'] != expected or
                record['estimated_full_seconds'] != projection(study, record['duration_ns']/1e9)):
            raise ValueError('Unexpected smoke fixture or projection')
    audit(study, stage, result)


def folder_for(path):
    resolved = path.resolve()
    if (RUNS.resolve() != RUNS or resolved.parent != RUNS or path.is_symlink()
            or not re.fullmatch(r'[a-z0-9-]+', resolved.name)):
        raise ValueError('Choose a new direct child directory under runs/')
    return resolved


def save(path, data):
    content = encode(data)+b'\n'
    if len(content) > 200*1024:
        raise ValueError('Output over size limit')
    with path.open('xb') as handle:
        handle.write(content)


def execute(study, stage, out, commit, device):
    if device == 'cpu' and stage not in ('smoke', 'pilot'):
        raise ValueError('CPU runs are for development only')
    if device == 'cuda' and (stage == 'pilot' or not re.fullmatch('[0-9a-f]{40}', commit)):
        raise ValueError('Need a pinned study commit and scored run profile')
    folder = folder_for(out)
    if stage in ('smoke', 'pilot'):
        folder.mkdir(parents=True, exist_ok=False)
    elif not folder.is_dir():
        raise ValueError('Missing smoke directory')
    identity = dict(commit=commit, suite=suite_hash(), versions=platform_info(device))
    if stage in ('full', 'review'):
        smoke = json.loads((folder/'smoke.json').read_bytes())
        verify(smoke, study, 'smoke', identity)
        if smoke['estimated_full_seconds'] > MAX_ESTIMATE:
            raise ValueError('Projection over limit')
    if stage == 'review':
        summary = json.loads((folder/'summary.json').read_bytes())
        verify(summary, study, 'full', identity)
        if summary['smoke_sha256'] != digest(smoke):
            raise ValueError('Smoke linkage failed')
        review = dict(study=study, commit=commit, suite=identity['suite'],
                      smoke_sha256=digest(smoke), summary_sha256=digest(summary),
                      models_checked=len(summary['models']),
                      integer_votes_checked=sum(m['vote_entries'] for m in summary['models'].values()),
                      decision=summary['result']['decision'])
        save(folder/'review.json', review)
        print(json.dumps(review))
        return
    if stage == 'full':
        if (folder/'summary.json').exists():
            raise FileExistsError('Existing result')
        # An interrupted job is never restarted automatically.
        (folder/'started').touch(exist_ok=False)
    record = run(study, stage, device)
    record['identity'] = identity
    if stage == 'full':
        record['smoke_sha256'] = digest(smoke)
    verify(record, study, stage, identity)
    name = 'summary' if stage == 'full' else stage
    save(folder/(name+'.json'), record)
    print(study, stage, 'suite', identity['suite'], 'fixture', record['fixture'],
          'seconds', record['duration_ns']/1e9, 'projection', record.get('estimated_full_seconds'),
          'decision', record['result']['decision'])


def expired(*_):
    raise TimeoutError('Stage exceeded eight minutes')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study', choices=TASKS, required=True)
    p.add_argument('--stage', choices=('pilot', 'smoke', 'full', 'review'), required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--commit', default='development')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = p.parse_args()
    signal.signal(signal.SIGALRM, expired)
    signal.alarm(480)
    execute(**vars(args))
