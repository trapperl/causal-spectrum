"""Read-only 173 handoff. Both JEPAs train, only confirmed evidence changes structure."""
import argparse
import copy
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

if __package__:
    from . import compare, data, guard, growing, learner, paired, parent174, refresh, train
else:
    import compare, data, guard, growing, learner, paired, parent174, refresh, train

check = guard.check
N = refresh.TRAIN
GROUPS = N//refresh.GROUP
TRACK = ('compound_reads_174', 'child_of_174_reads', 'correction_reads')
ERROR = (4, refresh.WINDOWS, 3, growing.D)


def load(f):
    return train.load(f, (train.GROWING_FORMAT,))


class Stage:
    """The uncommitted census. Indexed by actual recording, never group rank."""
    def __init__(self, epoch):
        self.order = (paired.order(epoch, N)[:, None] + np.arange(8)).reshape(-1)
        self.bank = refresh.PassBank(epoch, self.order)
        self.errors = np.empty((N, *ERROR), np.float16)

    def group(self, arms, tape, resources):
        cur = self.bank.cursor
        first = int(self.order[cur])
        records = [tape.read(i) for i in range(first, first+8)]
        pending = {}
        for j, h in enumerate(data.HORIZONS):
            batch = next(learner.scheduled(records, first, h, epoch=self.bank.epoch, large=True))
            arms[0].update(batch, first, h, collect=False)
            resources()
            result = arms[1].update(batch, first, h, collect=True)
            pending[h] = learner.evidence_batch([result])
            check(np.array_equal(pending[h][2], np.repeat(np.arange(first, first+8), 24)))
            error = arms[1].last_error.numpy().reshape(8, 24, 3, growing.D)
            check(np.isfinite(error).all())
            self.errors[first:first+8, j] = error
            arms[1].last_error = None
            resources()
        self.bank.observe(pending, first)

    def state_dict(self):
        rows = self.order[:self.bank.cursor]
        # Gather only filled rows. Never serialize the storage backing a view
        # of an unfinished pass or count a repeated example as a new source.
        return dict(bank=self.bank.state_dict(), error=torch.from_numpy(self.errors[rows]))

    def restore(self, state, group):
        cursor = group*8
        self.bank.load_state_dict(state['bank'], cursor)
        tensor = state['error']
        check(tensor.shape == (cursor, *ERROR) and tensor.dtype == torch.float16 and
              tensor.device.type == 'cpu')
        raw = tensor.numpy()
        for a in range(0, cursor, 32):
            part = raw[a:a+32]
            check(np.isfinite(part).all() and (np.abs(part) <= 2.).all())
        self.errors[self.order[:cursor]] = raw


def start(parent, digest, pin):
    check(parent['format'] == train.FORMAT and parent['pin'] == parent174.PIN173
          and parent['group'] == 0 and parent['epoch'] >= 1 and parent['train_count'] == N)
    return dict(parent, arms=copy.deepcopy(parent['arms']),
                format=train.GROWING_FORMAT, pin=pin, parent_digest=digest,
                parent_pin=parent174.PIN173, start_epoch=parent['epoch'], epoch_start=0,
                curve=list(parent['curve']), epoch_base=list(parent['epoch_base']),
                read_base={key: 0 for key in TRACK}, estimates=[], book=[], peak_allocated=0,
                stage=None)


def restore(obj, library, device, digest, pin, tape_digest):
    epoch, group = obj['epoch'], obj['group']
    check(obj['format'] == train.GROWING_FORMAT and obj['pin'] == pin
          and obj['parent_pin'] == parent174.PIN173 and obj['parent_digest'] == digest
          and obj['training_digest'] == tape_digest and obj['train_count'] == N
          and obj['versions'] == train.fresh(pin)['versions']
          and len(obj['curve']) == epoch and 0 < obj['start_epoch'] <= epoch
          and 0 <= group <= GROUPS and len(obj['arms']) == 2)
    arms = [learner.Arm(False, library, device), growing.GrowingArm(library, device)]
    for a, state in zip(arms, obj['arms']):
        a.load_state_dict(state)
        check(a.paired and a.step == paired.steps(epoch, group, N) and a.stats() == state['stats'])
    check(arms[1].graph.end == N)
    for scope in arms[1].graph.scopes:
        expected = epoch-1 if epoch > obj['start_epoch'] else None
        check(getattr(scope.graph, 'epoch', None) == expected)
    stage = Stage(epoch)
    if obj['stage'] is not None:
        stage.restore(obj['stage'], group)
    else:
        check(epoch == obj['start_epoch'] and group == 0)
    return arms, stage


def verify(f, library, digest, pin, tape_digest, epoch, group):
    obj = load(f)
    check((obj['epoch'], obj['group']) == (epoch, group) and obj['stage'] is not None)
    arms, _ = restore(obj, library, 'cpu', digest, pin, tape_digest)
    for a in arms:
        for m in (a.model, a.anchor):
            if m is not None:
                check(all(torch.isfinite(v).all().item() for v in m.state_dict().values()))
        opt = a.optimizer
        params = opt.param_groups[0]['params']
        check(len(params) == len({id(p) for p in params}) ==
              sum(p.requires_grad for p in a.model.parameters()))
        for p, state in opt.state.items():
            check(state['exp_avg'].shape == state['exp_avg_sq'].shape == p.shape)
            check(all(torch.isfinite(v).all().item() for v in state.values() if torch.is_tensor(v)))
    return True


def run(args, tape, g, parent, digest):
    gpu = args.device == 'cuda'
    if gpu:
        props = torch.cuda.get_device_properties(0)
        torch.cuda.set_per_process_memory_fraction((4*guard.GIB)/props.total_memory, 0)
        check(torch.cuda.is_bf16_supported())
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    torch.set_num_threads(1)
    check(any(tape.captions[:learner.WARM]) and min(np.diff(tape.ends)) >= 56)
    check(all((tape.ends[i+8]-tape.ends[i])*5072 < 512*guard.MIB for i in range(0, N, 8)))
    if args.continuation:
        obj = g.load(load)
        check((obj['epoch'], obj['group']) == (g.cursor['passes'], g.cursor['group'])
              and obj['start_epoch'] == parent['epoch'] and obj['stage'] is not None)
    else:
        obj = start(parent, digest, args.pin)
    arms, stage = restore(obj, args.noise, args.device, digest, args.pin, tape.digest)
    obj.update(arms=[None, None], stage=None)

    def resources():
        if gpu:
            obj['peak_allocated'] = max(obj['peak_allocated'], torch.cuda.max_memory_allocated())
            g.check(torch.cuda.max_memory_reserved())
        else:
            g.check()

    def save(status, reason):
        resources()
        check(stage.bank.cursor == 8*obj['group'] and stage.bank.epoch == obj['epoch'])
        obj.update(arms=[a.state_dict() for a in arms], stage=stage.state_dict())
        cursor = dict(passes=obj['epoch'], group=obj['group'], updates=[a.step for a in arms],
                      start_epoch=obj['start_epoch'], reason=reason, estimates=obj['estimates'],
                      curve=obj['curve'], train_count=N, versions=obj['versions'], seed=learner.SEED,
                      elapsed_s=g.elapsed, peaks=g.peaks.copy(), allocated_bytes=obj['peak_allocated'])
        resources()
        g.save(lambda f: torch.save(obj, f),
               lambda f: verify(f, args.noise, digest, args.pin, tape.digest, obj['epoch'], obj['group']),
               cursor, status=status)
        obj.update(arms=[None, None], stage=None)
        print(status, reason, 'passes', obj['epoch'], 'group', obj['group'],
              'steps_each', arms[0].step, 'elapsed_s', g.elapsed, flush=True)

    while True:
        epoch = obj['epoch']
        for group in range(obj['group'], GROUPS):
            started = time.monotonic()
            stage.group(arms, tape, resources)
            if gpu:
                torch.cuda.synchronize()
            dt = time.monotonic()-started
            resources()
            done = obj['group'] = group+1
            check(arms[0].step == arms[1].step == paired.steps(epoch, done, N))
            samples = obj['book']
            samples.append(dt)
            del samples[:-32]
            measured = len(samples) in (1, 4, 16)
            if measured:
                estimate = math.ceil(g.elapsed+1.5*sum(samples)/len(samples)*(GROUPS-done)+300)
                obj['estimates'].append(dict(group=done, first_pass_s=estimate))
                if estimate >= guard.WALL:
                    save('time_stop', 'projection')
                    return 1
            if g.remaining <= guard.CHUNK or (g.elapsed >= paired.TARGET and done < GROUPS):
                save('time_stop', 'training_limit')
                return 1
            if args.pause_after and (epoch-obj['start_epoch'])*GROUPS + done >= args.pause_after:
                save('paused', 'intentional')
                return 0
            if measured or done % 32 == 0 or g.since_save >= 600 or g.since_save + 2*dt >= 1200:
                save('running', 'training')
        # Last-group pauses resume here. Publish, score and advance together.
        if g.since_save >= 300:
            save('running', 'before_publication')
        growth = arms[1].publish(stage.bank, stage.errors, resources)
        for key in TRACK:
            current = arms[1].reads[key]
            growth[key] = current-obj['read_base'][key]
            obj['read_base'][key] = current
        row = {'pass': epoch+1, 'steps_per_model': arms[0].step, 'growth': growth}
        length = paired.steps(epoch+1, 0, N)-paired.steps(epoch, 0, N)
        for i, name in enumerate(('reference', 'enhanced')):
            row[name] = compare.evaluate(tape, N, learner.COUNT, arms[i].predict, resources)
            base = arms[i].losses['base']
            row[name]['training_objective_base'] = (base-obj['epoch_base'][i])/length
            obj['epoch_base'][i] = base
        row['elapsed_s'] = g.elapsed
        seconds = g.elapsed-obj['epoch_start']
        row['pass_s'] = seconds
        obj['epoch_start'] = g.elapsed
        obj['curve'].append(row)
        obj['epoch'], obj['group'] = epoch+1, 0
        stage = Stage(epoch+1)
        series = obj['curve'][obj['start_epoch']:]
        if paired.plateau(series):
            why = 'plateau'
        elif len(series) >= paired.PASSES:
            why = 'pass_limit'
        elif g.elapsed + 1.25*max(seconds, 1) + 300 >= paired.TARGET:
            why = 'time_budget'
        else:
            why = None
        save('complete' if why else 'running', why or 'pass')
        if why:
            return 0


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    for key in ('noise', 'tape', 'index', 'captions', 'out', 'parent'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--device', choices=('cuda',), required=True)
    p.add_argument('--pin', required=True)
    p.add_argument('--existing-bytes', required=True, type=int)
    p.add_argument('--pause-after', type=int, default=0)
    p.add_argument('--continue', dest='continuation', action='store_true')
    args = p.parse_args()
    guard.preflight(args.pin)
    check(args.pause_after >= 0)
    tape = data.Tape(args.tape, args.index, args.captions)
    with parent174.parent(args, tape) as (obj, digest), parent174.job(args, tape, digest) as g:
        return run(args, tape, g, obj, digest)


if __name__ == '__main__':
    sys.exit(guard.safe(main))
