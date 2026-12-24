"""126. Fixed-budget training, preflight and one paired evaluation on the 4090."""
import argparse
import gc
from hashlib import sha256
import math
from pathlib import Path
from time import perf_counter

import numpy as np

import assess126 as audit
import limits126
import network126 as net
import world126 as world

torch = net.torch
BATCH, STEPS = audit.BATCH, audit.STEPS
WARM = 256
LR = 0.00025
SEEDS = dict(small=126011, transformer=126012, large=126013)
ORDER = ('large', 'small', 'transformer')
CHECKS = (256, 512)+tuple(range(audit.VALIDATE, STEPS+1, audit.VALIDATE))


def rate(step):
    """Zero-based step. Warm to peak then decay to 10% of peak."""
    if not 0 <= step < STEPS:
        raise ValueError('Outside training schedule')
    if step < WARM:
        return LR*(step+1)/WARM
    return LR*(.55+.45*math.cos(math.pi*(step-WARM+1)/(STEPS-WARM)))


def settings():
    return dict(split_seeds=world.SPLITS, weight_seeds=SEEDS, batch=BATCH,
                worlds_per_model=BATCH*STEPS, updates=STEPS, peak_lr=LR, warmup=WARM,
                validation_steps=list(CHECKS), order=list(ORDER), training='FP32 AdamW / BF16 autocast',
                parameters={n: net.parameters(n) for n in net.NAMES},
                graph=world.scope_flow.design.ORIGIN)


def optimizer(model, fused):
    return torch.optim.AdamW(model.parameters(), lr=LR, betas=(.9, .95), weight_decay=.05,
                             eps=1e-8, fused=fused)


def construct(name, smoke=False):
    torch.manual_seed(SEEDS[name]+(100 if smoke else 0))
    model = net.build(name)
    if sum(p.numel() for p in model.parameters()) != net.parameters(name):
        raise ValueError('Architecture mismatch')
    return model.to('cuda')


def update(model, opt, step, x, target, device='cuda'):
    model.train()
    opt.zero_grad(set_to_none=True)
    for group in opt.param_groups:
        group['lr'] = rate(step)
    inputs = torch.as_tensor(x, device=device, dtype=torch.float32)
    labels = torch.as_tensor(target, device=device, dtype=torch.float32)
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == 'cuda'):
        logits = model(inputs)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), labels)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    loss_value = float(loss.detach().item())
    if not math.isfinite(loss_value):
        raise FloatingPointError('Nonfinite training loss')
    return loss_value


def inference(model):
    model.eval()
    def predict(features):
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
            inputs = torch.as_tensor(features, device='cuda', dtype=torch.float32)
            return model(inputs).float().sigmoid().cpu().numpy()
    return predict


def parity():
    """FP32 parity on both tiny architectures. Integer operations stay on CPU."""
    data, _ = world.training('smoke', 0, 4)
    x = torch.from_numpy(data).float()
    report = {}
    with torch.no_grad():
        for key in ('large', 'transformer'):
            model = net.tiny(key).eval()
            cpu = model(x)
            gpu = model.cuda()(x.cuda()).cpu()
            torch.testing.assert_close(gpu, cpu, rtol=2e-4, atol=2e-5)
            report[key] = float((gpu-cpu).abs().max().item())
    return report


def projection(timing):
    # Includes all validation and evaluation calls, plus fixed overhead and 30% margin.
    evaluations = len(CHECKS)*audit.VAL_BATCHES + len(audit.FINAL)*audit.TEST_BATCHES
    work = sum(d['train_s']*STEPS+d['eval_s']*evaluations for d in timing.values())
    return math.ceil(work*1.30+600)


def _bench(job, name):
    model = construct(name, smoke=True)
    opt = optimizer(model, True)
    def train(i):
        job.check()
        return update(model, opt, i, *world.training('smoke', i, BATCH))
    for i in range(3):
        train(i)
    torch.cuda.synchronize()
    start = perf_counter()
    losses = [train(i) for i in range(3, 15)]
    torch.cuda.synchronize()
    train_s = (perf_counter()-start)/len(losses)
    predict = inference(model)
    audit.assess(predict, 'smoke', 0)
    start = perf_counter()
    rows = [audit.assess(predict, 'smoke', i) for i in (1, 2)]
    torch.cuda.synchronize()
    eval_s = (perf_counter()-start)/len(rows)
    return dict(train_s=train_s, eval_s=eval_s, worlds_per_s=BATCH/train_s,
                final_loss=losses[-1], validation=audit.means(audit.reduce(rows)))


def cleanup():
    gc.collect()
    torch.cuda.empty_cache()


def smoke(job, report):
    job.stage = 'smoke'
    x, y = world.training('smoke', 0, BATCH)
    signature = sha256(x.tobytes()+y.tobytes()).hexdigest()
    if signature != 'bee95c74aafc41facd037b8b450cd7dda1c5715857aba156c5ec9c3b86f67165':
        raise ValueError('Different smoke inputs or labels')
    report['smoke_data'] = signature
    report['parity_max_abs'] = parity()
    report['smoke'] = {}
    for name in ORDER:
        report['smoke'][name] = _bench(job, name)
        job.partial(report)
        cleanup()
    report['projected_s'] = projection(report['smoke'])
    job.partial(report)
    if report['projected_s'] > job.remaining():
        raise TimeoutError('Smoke projection exceeds the budget')
    job.check()


def fingerprint(path):
    with path.open('rb') as fp:
        h = sha256()
        for chunk in iter(lambda: fp.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def _train(job, report, name, saved):
    job.stage = 'train-'+name
    model = construct(name)
    opt = optimizer(model, True)
    row = report['training'].setdefault(name, dict(updates=0, loss_sum=0., seconds=0., curve=[]))
    step = row['updates']
    if saved:
        if saved['name'] != name or saved['step'] != step:
            raise ValueError('Checkpoint and progress disagree')
        model.load_state_dict(saved.pop('weights'))
        opt.load_state_dict(saved.pop('optimizer'))
        torch.set_rng_state(saved['cpu_rng'])
        torch.cuda.set_rng_state(saved['cuda_rng'])
    elif step:
        raise ValueError('Missing saved optimizer')
    def checkpoint():
        current = dict(name=name, step=row['updates'], weights=model.state_dict(),
                       optimizer=opt.state_dict(), cpu_rng=torch.get_rng_state(),
                       cuda_rng=torch.cuda.get_rng_state())
        job.save(dict(report=report, current=current))
        job.partial(report)
    if not saved:
        checkpoint()
    start = perf_counter()
    for i in range(step, STEPS):
        job.check()
        loss = update(model, opt, i, *world.training('train', i, BATCH))
        row['updates'] = i+1
        row['loss_sum'] += loss
        row['last_loss'] = loss
        if i+1 in CHECKS:
            predict = inference(model)
            rows = [audit.assess(predict, 'validation', j) for j in range(audit.VAL_BATCHES)]
            row['curve'].append(dict(step=i+1, lr=rate(i), means=audit.means(audit.reduce(rows))))
        if (i+1) % 128 == 0 or job.due():
            row['seconds'] += perf_counter()-start
            job.partial(report)
            if job.due() or i+1 in CHECKS:
                checkpoint()
            start = perf_counter()
    filename = name+'.pt'
    row['bytes'] = job.export(filename, dict(commit=job.commit, name=name, step=STEPS,
                                              weights=model.state_dict()))
    row['sha256'] = fingerprint(job.out/filename)
    job.save(dict(report=report, current=None))
    job.partial(report)


def _restore(job, report, name):
    path = job.out/(name+'.pt')
    if fingerprint(path) != report['training'][name]['sha256']:
        raise ValueError('Changed trained model')
    prior = torch.load(path, map_location='cpu', weights_only=True)
    if prior['commit'] != job.commit or prior['step'] != STEPS or prior['name'] != name:
        raise ValueError('Unexpected trained model')
    model = construct(name)
    model.load_state_dict(prior['weights'])
    return inference(model)


def _evaluate(job, report, state):
    # All three exports exist and are sealed before opening either held-out stream.
    predictors = {n: _restore(job, report, n) for n in ORDER}
    for split in audit.FINAL:
        if split in report['test']:
            continue
        job.stage = 'test-'+split
        rows = [{arm: {k: np.array(v) for k, v in values.items()} for arm, values in r.items()}
                for r in state.pop('rows', [])]
        for i in range(len(rows), audit.TEST_BATCHES):
            job.check()
            batch = {}
            for n, predict in predictors.items():
                arms = audit.assess(predict, split, i)
                batch.update({n+'.'+p: metrics for p, metrics in arms.items()})
            rows.append(batch)
            if job.due() or (i+1) % 16 == 0:
                report['evaluation_progress'] = dict(split=split, batches=i+1)
                stored = [{arm: {k: v.tolist() for k, v in values.items()}
                           for arm, values in r.items()} for r in rows]
                job.save(dict(report=report, current=None, rows=stored))
                job.partial(report)
        report['test'][split] = audit.summarize(rows)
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
            raise ValueError('Unexpected resume configuration')
    else:
        report = dict(settings=settings(), training={}, test={})
        smoke(job, report)
        state = dict(report=report, current=None)
        job.save(state)
    for n in ORDER:
        if 'sha256' not in report['training'].get(n, {}):
            _train(job, report, n, state.pop('current', None))
            cleanup()
    _evaluate(job, report, state)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--commit', required=True)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    with limits126.Run(args.out, args.commit, args.resume) as job:
        run(job)
