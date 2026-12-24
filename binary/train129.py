"""129. Fit a completion model, freeze it, then learn the value of a question."""
import argparse
from hashlib import sha256
import math
from pathlib import Path
from time import perf_counter

import numpy as np

import assess129 as audit
import experiment129 as exp
import limits129 as limits
import network129 as net
import world129 as world
from train126 import cleanup, optimizer


torch = net.torch
SEEDS = dict(decoder=129011, ranker=129012)
STEPS = dict(decoder=8192, ranker=24576)
BATCH = dict(decoder=64, ranker=16)
PEAK = dict(decoder=.00025, ranker=.00015)
WARM = dict(decoder=256, ranker=512)
VALIDATE = dict(decoder=1024, ranker=2048)
VAL_BATCHES = dict(decoder=4, ranker=8)
SIGNATURE = '9e7ccaaa7c059919d92f616abc561d971272a75de195ae0ad9d212bf827395d8'


def settings():
    return dict(seeds=world.SEEDS, weight_seeds=SEEDS, steps=STEPS, batch=BATCH,
                parameters={k: net.parameters(k) for k in net.NAMES},
                peak_lr=PEAK, warmup=WARM, validate=VALIDATE, validation_batches=VAL_BATCHES,
                candidates=exp.QUESTIONS, micro=exp.MICRO, forecasts=4, horizon=world.HORIZON,
                side=world.N, grains=world.GRAINS, worlds_per_test=audit.BATCH*audit.BATCHES,
                graph=exp.physics.world126.scope_flow.design.ORIGIN, tests=limits.TESTS,
                compute='FP32 AdamW, BF16 autocast, exact Boolean transitions',
                counterfactual_boards=STEPS['ranker']*BATCH['ranker']*exp.QUESTIONS)


def rate(name, i):
    steps, warm, peak = STEPS[name], WARM[name], PEAK[name]
    if not 0 <= i < steps:
        raise ValueError('Invalid update index')
    if i < warm:
        return peak*(i+1)/warm
    return peak*(.55+.45*math.cos(math.pi*(i-warm+1)/(steps-warm)))


def construct(name, smoke=False):
    torch.manual_seed(SEEDS[name]+(100 if smoke else 0))
    model = net.build(name)
    if sum(p.numel() for p in model.parameters()) != net.parameters(name):
        raise ValueError('Incorrect architecture')
    return model.cuda()


def example(name, split, index, decoder, device, batch):
    if split not in (name, 'smoke'):
        raise ValueError('Expected a training stream')
    if name == 'ranker':
        return exp.teach(decoder, split, index, batch, device)
    e = world.episode(split, index, batch)
    ev, truth = exp.calibrate(e, device, train_decoder=True)
    return ev.features(), truth.float()


def update(model, opt, name, index, x, target):
    """One optimizer step. Split only between worlds, never within a choice set."""
    model.train()
    for group in opt.param_groups:
        group['lr'] = rate(name, index)
    opt.zero_grad(set_to_none=True)
    chunk = len(x) if name == 'decoder' else exp.MICRO
    total = 0.
    for inputs, labels in zip(x.split(chunk), target.split(chunk), strict=True):
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
            output = model(inputs)
        if name == 'decoder':
            unknown = 1.-inputs[..., :2]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(output, labels, reduction='none')
            loss = (loss*unknown).sum()/unknown.sum().clamp_min(1.)
        else:
            center = output.mean(dim=1, keepdim=True)
            loss = (output-center-labels).square().mean()+.0001*center.square().mean()
        loss = loss*(len(inputs)/len(x))
        loss.backward()
        total = total+loss.detach()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    value = float(total.item())
    if not math.isfinite(value):
        raise FloatingPointError('Nonfinite training loss')
    opt.step()
    return value


def validate(name, model, decoder):
    model.eval()
    n = VAL_BATCHES[name]
    if name == 'decoder':
        right, count = 0, 0
        for j in range(n):
            e = world.episode('validation', j, BATCH[name])
            ev, truth = exp.calibrate(e, 'cuda', train_decoder=True)
            maps = exp._predict(model, ev.features()) >= 0
            right += int(((maps == truth) & ~ev.known).sum().item())
            count += int((~ev.known).sum().item())
        return dict(unknown_accuracy=right/count)
    rows = [exp.evaluate(decoder, model, 'validation', j, audit.BATCH, 'cuda') for j in range(n)]
    summary = audit.summarize(rows, n*audit.BATCH)
    return dict(errors={k: v['errors'] for k, v in summary['means'].items()},
                vs_variance=summary['paired']['variance'])


def projection(timing):
    work = 0.
    for name in net.NAMES:
        train = timing[name]['seconds_per_update']
        val = timing[name]['seconds_per_validation']
        if not all(math.isfinite(x) and x > 0 for x in (train, val)):
            raise ValueError('Invalid throughput')
        work += STEPS[name]*train+(STEPS[name]//VALIDATE[name])*val
    per_test = timing['seconds_per_test_batch']
    if not math.isfinite(per_test) or per_test <= 0:
        raise ValueError('Invalid evaluation time')
    work += len(audit.FINAL)*audit.BATCHES*per_test
    return math.ceil(work*1.30+600)


def benchmark(job, name, decoder):
    model = construct(name, smoke=True)
    opt = optimizer(model, True)
    def step(i):
        job.check()
        x, target = example(name, 'smoke', i, decoder, 'cuda', BATCH[name])
        return update(model, opt, name, i, x, target)
    for i in range(3):
        step(i)
    torch.cuda.synchronize()
    start = perf_counter()
    losses = [step(i) for i in range(3, 15)]
    torch.cuda.synchronize()
    elapsed = (perf_counter()-start)/len(losses)
    start = perf_counter()
    validate(name, model, decoder)
    val = perf_counter()-start
    return model.requires_grad_(False).eval(), dict(
        seconds_per_update=elapsed, worlds_per_s=BATCH[name]/elapsed,
        seconds_per_validation=val, last_loss=losses[-1])


def smoke(job, report):
    job.stage = 'smoke'
    if world.signature() != SIGNATURE:
        raise ValueError('Wrong smoke generator')
    report['smoke_data'] = SIGNATURE
    report['parity'] = dict(network_max_abs=net.parity(), motion=exp.physics.parity(),
                            menu=exp.menu.parity(), trajectories=exp.parity())
    timing = report['smoke'] = {}
    job.partial(report)
    decoder, timing['decoder'] = benchmark(job, 'decoder', None)
    cleanup()
    ranker, timing['ranker'] = benchmark(job, 'ranker', decoder)
    start = perf_counter()
    rows = [exp.evaluate(decoder, ranker, 'stress', i, audit.BATCH, 'cuda') for i in range(4)]
    timing['seconds_per_test_batch'] = (perf_counter()-start)/4
    audit.summarize(rows, audit.BATCH*4)
    report['projected_s'] = projection(timing)
    job.partial(report)
    if report['projected_s'] > job.remaining():
        raise TimeoutError('Projected work exceeds original budget')
    job.check()


def fingerprint(path):
    digest = sha256()
    with path.open('rb') as src:
        for chunk in iter(lambda: src.read(2**20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def restore(job, report, name):
    path = job.out/(name+'.pt')
    row = report['training'][name]
    if path.is_symlink() or path.stat().st_size != row['bytes'] or fingerprint(path) != row['sha256']:
        raise ValueError('Export integrity failure')
    data = torch.load(path, map_location='cpu', weights_only=True)
    if (data['name'] != name or data['step'] != STEPS[name] or data['commit'] != job.commit
            or data['decoder_sha256'] != (None if name == 'decoder'
                                          else report['training']['decoder']['sha256'])):
        raise ValueError('Wrong export')
    model = construct(name)
    model.load_state_dict(data['weights'], strict=True)
    return model.requires_grad_(False).eval()


def sample_gpu(row):
    """Optional device-wide samples, never inferred from memory or wall time."""
    meter = row.setdefault('gpu_utilization_pct', dict(samples=0))
    if meter.get('unavailable'):
        return
    try:
        value = float(torch.cuda.utilization(0))
        if not 0 <= value <= 100:
            raise ValueError('Invalid utilization reading')
    except Exception:  # NVML exceptions vary with the optional driver binding
        meter['unavailable'] = True
        return
    meter['samples'] += 1
    meter['mean'] = meter.get('mean', 0.)+(value-meter.get('mean', 0.))/meter['samples']
    meter['max'] = max(value, meter.get('max', 0.))


def fit(job, report, name, decoder, saved):
    job.stage = 'train-'+name
    model = construct(name)
    opt = optimizer(model, True)
    row = report['training'].setdefault(name, dict(updates=0, loss_sum=0., seconds=0., curve=[]))
    if saved:
        if saved['name'] != name or saved['step'] != row['updates']:
            raise ValueError('Optimizer and progress disagree')
        model.load_state_dict(saved.pop('weights'))
        opt.load_state_dict(saved.pop('optimizer'))
        torch.set_rng_state(saved.pop('cpu_rng'))
        torch.cuda.set_rng_state(saved.pop('cuda_rng'))
    elif row['updates']:
        raise ValueError('Missing optimizer')
    def checkpoint():
        state = dict(name=name, step=row['updates'], weights=model.state_dict(),
                     optimizer=opt.state_dict(), cpu_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state())
        job.save(dict(report=report, current=state))
        job.partial(report)
    checkpoint()
    start = perf_counter()
    for i in range(row['updates'], STEPS[name]):
        job.check()
        x, target = example(name, name, i, decoder, 'cuda', BATCH[name])
        loss = update(model, opt, name, i, x, target)
        row['updates'] = i+1
        row['last_loss'] = loss
        row['loss_sum'] += loss
        if (i+1) % 128 == 0:
            sample_gpu(row)
        scheduled = (i+1) % VALIDATE[name] == 0
        if scheduled:
            row['curve'].append(dict(step=i+1, lr=rate(name, i), **validate(name, model, decoder)))
        if (i+1) % 128 == 0 or job.due() or scheduled:
            row['seconds'] += perf_counter()-start
            if (i+1) % 1024 == 0 or scheduled or job.due():
                checkpoint()
            else:
                job.partial(report)
            start = perf_counter()
    if any(not torch.isfinite(p).all().item() for p in model.parameters()):
        raise FloatingPointError('Invalid model weights')
    artifact = dict(name=name, commit=job.commit, step=STEPS[name], weights=model.state_dict(),
                    decoder_sha256=None if decoder is None else report['training']['decoder']['sha256'])
    filename = name+'.pt'
    row['bytes'] = job.export(filename, artifact)
    row['sha256'] = fingerprint(job.out/filename)
    row['worlds_per_s'] = STEPS[name]*BATCH[name]/row['seconds']
    job.save(dict(report=report, current=None))
    job.partial(report)


def evaluate(job, report, state, decoder, ranker):
    for split in audit.FINAL:
        if split in report['test']:
            continue
        job.stage = 'test-'+split
        if state.get('split', split) != split:
            raise ValueError('Inconsistent evaluation checkpoint')
        state.pop('split', None)
        rows = [{p: {k: np.asarray(a) for k, a in row.items()} for p, row in batch.items()}
                for batch in state.pop('rows', [])]
        for i in range(len(rows), audit.BATCHES):
            job.check()
            rows.append(exp.evaluate(decoder, ranker, split, i, audit.BATCH, 'cuda'))
            if (i+1) % 128 == 0 or job.due():
                report['evaluation_progress'] = dict(split=split, batches=i+1)
                data = [{p: {k: a.tolist() for k, a in row.items()} for p, row in b.items()} for b in rows]
                job.save(dict(report=report, current=None, split=split, rows=data))
                job.partial(report)
        report['test'][split] = audit.summarize(rows, audit.BATCH*audit.BATCHES)
        job.save(dict(report=report, current=None))
        job.partial(report)
    report['decision'] = audit.decision(report['test'])
    job.stage = 'complete'
    job.finish(report)


def run(job):
    if job.resume:
        state = job.load()
        report = state['report']
        if report['settings'] != settings() or 'projected_s' not in report:
            raise ValueError('Resume configuration differs')
    else:
        report = dict(settings=settings(), training={}, test={})
        smoke(job, report)
        cleanup()
        state = dict(report=report, current=None)
        job.save(state)
    active = state.pop('current', None)
    if 'sha256' not in report['training'].get('decoder', {}):
        fit(job, report, 'decoder', None, active)
        active = None
        cleanup()
    decoder = restore(job, report, 'decoder')
    if 'sha256' not in report['training'].get('ranker', {}):
        fit(job, report, 'ranker', decoder, active)
        cleanup()
    ranker = restore(job, report, 'ranker')
    evaluate(job, report, state, decoder, ranker)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--commit', required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    with limits.Run(args.out, args.commit, args.resume) as job:
        run(job)
