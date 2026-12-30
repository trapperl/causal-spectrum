"""Long matched training. Every committed group contains equal steps in both arms."""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

if __package__:
    from . import compare, data, guard, train
    from .learner import Arm, SEED, WARM, scheduled, evidence_batch
else:
    import compare, data, guard, train
    from learner import Arm, SEED, WARM, scheduled, evidence_batch

check = guard.check
TARGET = 7*3600 + 30*60
PASSES = 96


def steps(epoch, group, count):
    total = epoch*(count//8) + group
    return 4*total + 28*min(total, WARM//8)


def order(epoch, count):
    groups = np.arange(count//8)*8
    if epoch:
        np.random.default_rng([SEED, epoch]).shuffle(groups)
    return groups


def joint_group(arms, records, tape, first, epoch, resources):
    """Both networks see the same tensors. No shared parameters or optimizer."""
    if epoch == 0 and first < WARM:
        for a in arms:
            a.group(records, first, tape, resources)
        return
    pending = {}
    for h in data.HORIZONS:
        batch = next(scheduled(records, first, h, epoch=epoch, large=True))
        for i, a in enumerate(arms):
            result = a.update(batch, first, h, collect=not epoch)
            resources()
            if not epoch and i == 1:
                pending[h] = evidence_batch([result])
    if not epoch:
        arms[1].graph.observe(pending, first+8)
    # Repeats update every neural layer. They are not additional independent
    # source votes for a grouping, a witness or a graph promotion.


def stalled(losses):
    best, misses = math.inf, 0
    for loss in losses:
        if loss < .995*best:
            best, misses = loss, 0
        else:
            misses += 1
    return misses >= 4


def plateau(curve):
    return len(curve) >= 6 and all(
        stalled([row[name]['loss'] for row in curve]) for name in ('reference', 'enhanced'))


def verify(f, library, pin, epoch, group, count):
    obj = train.load(f)
    check(obj['pin'] == pin and obj['epoch'] == epoch and obj['group'] == group)
    check(count == obj['train_count'] and len(obj['curve']) == epoch)
    for i, state in enumerate(obj['arms']):
        arm = Arm(bool(i), library, 'cpu')
        arm.load_state_dict(state)
        check(arm.paired and arm.step == steps(epoch, group, count))
        if arm.graph:
            check(arm.graph.end == (count if epoch else group*8))
        check(arm.stats() == state['stats'])
        for m in (arm.model, arm.anchor):
            if m is not None:
                check(all(torch.isfinite(v).all().item() for v in m.state_dict().values()))
        for values in arm.optimizer.state.values():
            check(all(torch.isfinite(v).all().item() for v in values.values() if torch.is_tensor(v)))
        del arm
    return True


def load_parent(folder, identity, pin):
    """Explicit new run only. No recovery of a failed job, no mutation of its files."""
    folder = Path(folder).absolute()
    check(guard.RUNS in folder.parents and '..' not in folder.parts)
    manifest = folder/'current.json'
    check(guard._ordinary(manifest) <= guard.MIB)
    state = json.loads(manifest.read_bytes())
    check(state['status'] == 'complete' and state['identity'] == identity)
    f = folder/f"model-{state['generation']:06d}.pt"
    check(guard._digest(f) == state['digest'])
    with f.open('rb') as src:
        prev = train.load(src)
    check(prev['group'] == 0 and prev['pin'] == pin)
    return prev


def run(args, tape, evaluation, g):
    gpu = args.device == 'cuda'
    if gpu:
        props = torch.cuda.get_device_properties(0)
        torch.cuda.set_per_process_memory_fraction((4*guard.GIB)/props.total_memory, 0)
        check(torch.cuda.is_bf16_supported())
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    torch.set_num_threads(1)
    count, stop = (1600, 1661) if args.tail else (1200, 1600)
    check(any(tape.captions[:WARM]) and min(np.diff(tape.ends)) >= 56)
    if args.tail:
        check(len(evaluation) == 61 and min(np.diff(evaluation._ends)) >= 48)
    check(all((tape.ends[i+8]-tape.ends[i])*5072 < 512*guard.MIB for i in range(0, count, 8)))
    fresh = train.fresh(args.pin)
    fresh.update(epoch=0, group=0, train_count=count, training_digest=tape.digest,
                 curve=[], epoch_base=[0., 0.], epoch_start=0, start_epoch=0,
                 book={}, estimates=[], peak_allocated=0)
    if args.continuation:
        obj = g.load(train.load)
        check((obj['epoch'], obj['group']) == (g.cursor['passes'], g.cursor['group']))
    elif args.parent:
        obj = load_parent(args.parent, g.identity, args.pin)
        obj.update(start_epoch=obj['epoch'], epoch_start=0, estimates=[], book={}, peak_allocated=0)
    else:
        obj = fresh
    check(obj['versions'] == fresh['versions'] and obj['training_digest'] == tape.digest
          and obj['train_count'] == count)
    arms = [Arm(bool(i), args.noise, args.device) for i in range(2)]
    for a, state in zip(arms, obj['arms']):
        a.paired = True
        if state is not None:
            a.load_state_dict(state)
        check(a.step == steps(obj['epoch'], obj['group'], count))
    obj['arms'] = [None, None]

    def resources():
        if gpu:
            obj['peak_allocated'] = max(obj['peak_allocated'], torch.cuda.max_memory_allocated())
            g.check(torch.cuda.max_memory_reserved())
        else:
            g.check()

    def save(status, why):
        resources()
        # Host-only snapshot materialization. Conditional graph evidence is
        # private and bounded. Keep the two complete optimizer states together.
        obj['arms'] = [a.state_dict() for a in arms]
        cursor = dict(passes=obj['epoch'], group=obj['group'], updates=[a.step for a in arms],
                      reason=why, estimates=obj['estimates'], curve=obj['curve'],
                      train_count=count, versions=obj['versions'], seed=SEED,
                      elapsed_s=g.elapsed, peaks=g.peaks.copy(), allocated_bytes=obj['peak_allocated'])
        resources()
        g.save(lambda f: torch.save(obj, f),
               lambda f: verify(f, args.noise, args.pin, obj['epoch'], obj['group'], count),
               cursor, status=status)
        obj['arms'] = [None, None]
        print(status, why, 'passes', obj['epoch'], 'group', obj['group'],
              'steps_each', arms[0].step, 'elapsed_s', g.elapsed, flush=True)

    total = count//8
    while True:
        epoch = obj['epoch']
        indices = order(epoch, count)
        for group in range(obj['group'], total):
            first = int(indices[group])
            start = time.monotonic()
            records = [tape.read(i) for i in range(first, first+8)]
            joint_group(arms, records, tape, first, epoch, resources)
            del records
            if gpu:
                torch.cuda.synchronize()
            dt = time.monotonic()-start
            resources()
            done = group+1
            obj['group'] = done
            check(arms[0].step == arms[1].step == steps(epoch, done, count))
            book = obj['book']
            # Include the actual warm-up and the first large batch in timing.
            category = 'warm' if epoch == 0 and first < WARM else 'large'
            samples = book.setdefault(category, [])
            samples.append(dt)
            del samples[:-32]
            pace = sum(samples)/len(samples)
            measured = len(samples) in (1, 4, 16)
            if measured:
                estimate = math.ceil(g.elapsed+1.5*pace*(total-done)+300)
                obj['estimates'].append(dict(phase=category, group=done, first_pass_s=estimate))
                if estimate >= guard.WALL:
                    save('time_stop', 'projection')
                    return 1
            if g.remaining <= guard.CHUNK or (g.elapsed >= TARGET and done < total):
                save('time_stop', 'training_limit')
                return 1
            if args.pause_after and epoch*total+done >= args.pause_after:
                save('paused', 'intentional')
                return 0
            if (measured or done % 32 == 0 or g.since_save >= 600 or
                    g.since_save + 2*dt >= 1200):
                save('running', 'training')
        # A pause at the last group resumes here before evaluation.
        if g.since_save >= 300:
            save('running', 'before_scoring')
        row = {'pass': epoch+1, 'steps_per_model': arms[0].step}
        length = steps(epoch+1, 0, count)-steps(epoch, 0, count)
        for i, name in enumerate(('reference', 'enhanced')):
            row[name] = compare.evaluate(evaluation, count, stop, arms[i].predict, resources)
            base = arms[i].losses['base']
            row[name]['training_objective_base'] = (base-obj['epoch_base'][i])/length
            obj['epoch_base'][i] = base
        row['elapsed_s'] = g.elapsed
        seconds = g.elapsed-obj['epoch_start']
        row['pass_s'] = seconds
        obj['epoch_start'] = g.elapsed
        obj['curve'].append(row)
        obj['epoch'], obj['group'] = epoch+1, 0
        series = obj['curve'][obj['start_epoch']:]
        if plateau(series):
            why = 'plateau'
        elif len(series) >= PASSES:
            why = 'pass_limit'
        elif g.elapsed + 1.25*max(seconds, 1) + 300 >= TARGET:
            why = 'time_budget'
        else:
            why = None
        save('complete' if why else 'running', why or 'pass')
        if why:
            return 0


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    for key in ('noise', 'tape', 'index', 'captions', 'out'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--device', choices=('cpu', 'cuda'), required=True)
    p.add_argument('--pin', required=True)
    p.add_argument('--existing-bytes', required=True, type=int)
    p.add_argument('--pause-after', type=int, default=0)
    p.add_argument('--tail-approved-locally', dest='tail', action='store_true',
                   help='only after separate local authorization for training-tail scoring')
    how = p.add_mutually_exclusive_group()
    how.add_argument('--parent', type=Path, help='new continuation from a completed paired run')
    how.add_argument('--continue', dest='continuation', action='store_true')
    args = p.parse_args()
    guard.preflight(args.pin)
    check(args.pause_after >= 0)
    tape = data.Tape(args.tape, args.index, args.captions)
    evaluation = tape
    identity = tape.digest
    if args.tail:
        if __package__:
            from .tail import Evaluation
        else:
            from tail import Evaluation
        evaluation = Evaluation(tape, args.index, args.captions)
        identity += ':'+evaluation.digest
    identity += ':'+guard._digest(args.noise)
    paths = [tape.rgb, tape.pcm, args.index, args.captions, args.noise]
    with guard.Guard(args.out, args.pin, args.existing_bytes, identity, gpu=args.device == 'cuda',
                     continuation=args.continuation, inputs=paths) as g:
        return run(args, tape, evaluation, g)


if __name__ == '__main__':
    sys.exit(guard.safe(main))
