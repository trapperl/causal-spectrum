"""Run one pinned, serial 173 job. No downloads or automatic retries."""
import argparse
import gc
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

if __package__:
    from . import data, guard, score
    from .learner import Arm, TRAIN, COUNT, SEED, STEPS, PER_GROUP
else:
    import data, guard, score
    from learner import Arm, TRAIN, COUNT, SEED, STEPS, PER_GROUP


PHASES = ('train_reference', 'train_enhanced', 'score_reference', 'score_enhanced')
END = (TRAIN, TRAIN, COUNT, COUNT)
BEGIN = (0, 0, TRAIN, TRAIN)
FORMAT = 'CSNEURAL173-1'
GROWING_FORMAT = 'CSNEURAL174-1'
check = guard.check


def load(stream, formats=(FORMAT,)):
    # Only project-owned private files after verification against the cursor.
    obj = torch.load(stream, map_location='cpu', weights_only=True)
    check(obj['format'] in formats and obj['seed'] == SEED and
          len(obj['arms']) == len(obj['tallies']) == 2)
    return obj


def verify(stream, library, step, first, pin):
    obj = load(stream)
    check(obj['pin'] == pin and obj['phase'] == step and obj['first'] == first)
    for idx, state in enumerate(obj['arms']):
        if state is None:
            check(step < idx or (step == idx and first == 0))
            continue
        arm = Arm(bool(idx), library, 'cpu')
        arm.load_state_dict(state)
        expected = first*PER_GROUP//8 if step == idx else STEPS
        check(arm.step == expected)
        for v in arm.model.state_dict().values():
            check(torch.isfinite(v).all().item())
        if arm.anchor is not None:
            check(all(torch.isfinite(v).all().item() for v in arm.anchor.state_dict().values()))
        for values in arm.optimizer.state.values():
            check(all(torch.isfinite(v).all().item() for v in values.values() if torch.is_tensor(v)))
        check(arm.stats() == state['stats'])
        del arm
    return True


def fresh(pin):
    return dict(format=FORMAT, pin=pin, seed=SEED, phase=0, first=0, train_count=TRAIN,
                arms=[None, None], tallies=[{}, {}], timings=[[], [], [], []],
                estimates=[], reports={}, versions=dict(torch=str(torch.__version__),
                cuda=str(torch.version.cuda), python=sys.version.split()[0], numpy=str(np.__version__)))


def progress(obj, g):
    idx = obj['phase']
    return dict(phase=PHASES[idx] if idx < 4 else 'done', first=obj['first'],
                updates=[a['stats']['updates'] if a else 0 for a in obj['arms']],
                estimates=obj['estimates'], elapsed_s=g.elapsed, peaks=g.peaks.copy(),
                training=[a['stats'] if a else {} for a in obj['arms']],
                stage_s=[round(sum(t), 3) for t in obj['timings']],
                versions=obj['versions'], seed=SEED, **obj['reports'])


def projection(obj, g):
    # During the baseline allow up to 4 times the measured group time for
    # the full branch. Then use actual enhanced work, including discovery.
    def average(seq):
        return sum(seq)/max(len(seq), 1)
    times = obj['timings']
    ref = average(times[0])
    full = max(average(times[1][-12:]), average(times[1]))
    if len(times[1]) < 20:
        full = max(full, 4*ref)
    todo = (150-len(times[0]))*ref + (150-len(times[1]))*full
    # Higher of budgeted and observed score times, plus checkpoint reserve.
    comparison = sum((50-len(t))*max(6., average(t)) for t in times[2:])
    return int(g.elapsed + (todo+comparison)*1.5 + 300)


def run(args, tape, g):
    device = torch.device(args.device)
    gpu = device.type == 'cuda'
    if gpu:
        # Set before allocating either arm. Reserved includes allocated.
        props = torch.cuda.get_device_properties(device)
        torch.cuda.set_per_process_memory_fraction((4*guard.GIB)/props.total_memory, device)
        check(torch.cuda.is_bf16_supported())
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(1)
    obj = g.load(load) if args.continuation else fresh(args.pin)
    if not args.continuation:
        obj['training_digest'] = tape.digest
    check(obj['training_digest'] == tape.digest)
    check(obj['pin'] == args.pin and obj['phase'] < 4)
    if args.continuation:
        check(obj['versions'] == fresh(args.pin)['versions'])
        check(g.cursor['first'] == obj['first'] and g.cursor['phase'] == PHASES[obj['phase']])
    check(len(tape) == COUNT and min(np.diff(tape.ends)) >= 56)
    check(any(tape.captions[:128]))
    check(max(tape.ends[i+8]-tape.ends[i] for i in range(0, COUNT, 8))*5072 < 512*guard.MIB)

    def resources():
        if gpu:
            reserved = torch.cuda.max_memory_reserved(device)
            allocated = torch.cuda.max_memory_allocated(device)
            obj['reports']['peak_allocated_bytes'] = max(obj['reports'].get('peak_allocated_bytes', 0),
                                                         int(allocated))
            g.check(gpu_bytes=reserved)
        else:
            g.check()

    while obj['phase'] < 4:
        phase = obj['phase']
        idx = phase % 2
        worker = Arm(bool(idx), args.noise, device)
        if obj['arms'][idx] is not None:
            worker.load_state_dict(obj['arms'][idx])
        first = obj['first']
        check(first % 8 == 0 and first == BEGIN[phase]+8*len(obj['timings'][phase]))
        while first < END[phase]:
            begin = time.monotonic()
            records = [tape.read(i) for i in range(first, first+8)]
            if phase < 2:
                worker.group(records, first, tape, resources)
                if first+8 in (128, 600):
                    worker.gap(records, [tape.read(i) for i in range(first+8, first+16)], first+8)
            else:
                check(worker.step == STEPS)
                score.score_group(records, worker.predict, obj['tallies'][idx])
            del records
            if gpu:
                torch.cuda.synchronize(device)
            resources()
            first += 8
            obj['first'] = first
            obj['timings'][phase].append(time.monotonic()-begin)
            groups = sum(map(len, obj['timings']))
            estimate = projection(obj, g)
            sample = len(obj['timings'][phase]) in (1, 4, 20) or first == END[phase]
            if sample:
                obj['estimates'].append([phase, first, estimate])
            complete = phase == 3 and first == COUNT
            marker = 'running'
            if complete:
                result = score.summary(*obj['tallies'])
                check(result['pairs'] == 200)
                obj['reports']['results'] = result
                marker = 'complete'
            elif estimate >= guard.WALL or g.remaining < guard.CHUNK:
                marker = 'time_stop'
            elif args.pause_after and groups >= args.pause_after:
                marker = 'paused'
            if (sample or first % 64 == 0 or marker != 'running'
                    or g.since_save >= 600 or g.since_save + 2*obj['timings'][phase][-1] >= 1200):
                if phase < 2:
                    obj['arms'][idx] = worker.state_dict()
                if first == END[phase]:
                    obj['phase'] += 1
                    obj['first'] = BEGIN[obj['phase']] if obj['phase'] < 4 else COUNT
                cursor = progress(obj, g)
                resources()
                g.save(lambda f: torch.save(obj, f),
                       lambda f: verify(f, args.noise, obj['phase'], obj['first'], args.pin),
                       cursor, status=marker)
                print(marker, PHASES[phase], first, 'elapsed', g.elapsed,
                      'projected', estimate, flush=True)
                if marker != 'running':
                    return 1 if marker == 'time_stop' else 0
        del worker
        gc.collect()
        if gpu:
            torch.cuda.empty_cache()
    raise RuntimeError('unexpected end of schedule')


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    for key in ('tape', 'index', 'captions', 'out', 'noise'):
        p.add_argument('--'+key, required=True, type=Path)
    p.add_argument('--device', choices=('cpu', 'cuda'), required=True)
    p.add_argument('--pin', required=True)
    p.add_argument('--existing-bytes', required=True, type=int)
    p.add_argument('--pause-after', default=0, type=int)
    p.add_argument('--continue', dest='continuation', action='store_true')
    args = p.parse_args()
    guard.preflight(args.pin)
    check(args.pause_after >= 0)
    tape = data.Tape(args.tape, args.index, args.captions)
    paths = [tape.rgb, tape.pcm, args.index, args.captions, args.noise]
    identity = tape.digest + ':' + guard._digest(args.noise)
    with guard.Guard(args.out, args.pin, args.existing_bytes, identity, gpu=args.device == 'cuda',
                     continuation=args.continuation, inputs=paths) as g:
        return run(args, tape, g)


if __name__ == '__main__':
    sys.exit(guard.safe(main))
