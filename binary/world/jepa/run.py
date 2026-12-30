"""One private, serial JEPA fit, continuation and frozen comparison on Linux."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time

if __package__:
    from .tape import emit, continuous, CAPTION_CUTS
else:
    from tape import emit, continuous, CAPTION_CUTS


check = continuous.check
RUNS = Path(__file__).resolve().parents[3] / 'runs'
MIB = 1 << 20
GIB = 1 << 30
DISK = 20_000_000_000
STAGE = 2_500_000_000
SLOT = 512 * MIB
RESERVE = 128 * MIB
WALL = 8 * 3600 + 55 * 60
CHUNK = 24 * 60
NS = 1_000_000_000
now = time.monotonic_ns


def digest(path):
    with continuous.ordinary(path) as src:
        return hashlib.file_digest(src, 'sha256').hexdigest()


def commit(folder, state):
    tmp = folder / 'writing.json'
    with tmp.open('x') as dst:
        json.dump(state, dst, sort_keys=True)
        dst.flush()
        os.fsync(dst.fileno())
    os.replace(tmp, folder / 'current.json')
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def worker(world, args, deadline):
    def limits():
        for kind, maximum in ((resource.RLIMIT_AS, 10 * GIB), (resource.RLIMIT_FSIZE, SLOT)):
            _, hard = resource.getrlimit(kind)
            bound = maximum if hard == resource.RLIM_INFINITY else min(maximum, hard)
            resource.setrlimit(kind, (bound, bound))

    left = (deadline - now()) // NS
    check(left > 0, 'stage expired')
    result = subprocess.run([world, *args], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, check=True, timeout=left, preexec_fn=limits)
    check(0 < len(result.stdout) <= 64*1024, 'unexpected worker output')
    return result.stdout.decode('ascii')


def validate(info, cursor, frames, fit):
    check(info.split()[:7] == ['CSJEPA1', 'records', str(cursor), 'frames', str(frames),
                              'contexts', str(fit)], 'bad model cursor')


def expired(_signum, _frame):
    # subprocess.run also terminates its worker when this interrupts it.
    raise TimeoutError('stage expired')


def arm(deadline):
    left = (deadline - now()) // NS
    check(left > 0, 'deadline passed')
    signal.alarm(left)


def packet_size(tape, start, stop):
    frames = tape.ends[stop] - tape.ends[start]
    return frames * (continuous.RGB + continuous.PCM) + sum(
        10 + len(caption) for caption in tape.captions[start:stop])


def snapshot(out, cursor):
    return out / f'model-{cursor:04d}.jepa'


def boundary(tape, start, train, max_frames):
    stop = start + 1
    while (stop < min(train, start + 100) and
           tape.ends[stop+1] - tape.ends[start] <= max_frames):
        stop += 1
    return stop


def run(args, tape, *, fit=512, train=1200, begin=None):
    """Fixture tests may inject a smaller synthetic tape. CLI fixes all boundaries."""
    timed = begin is not None
    begin = now() if begin is None else begin
    out = args.out
    count = len(tape.captions)
    check(0 < fit <= train < count <= continuous.COUNT, 'bad source split')
    check(not out.is_symlink() and not any(p.is_symlink() for p in out.parents)
          and RUNS in out.resolve().parents and '..' not in out.parts,
          'expected a private run folder')
    check(not out.resolve().relative_to(RUNS).parts[0].startswith(('170', '171')),
          'reserved prior run')
    files = {args.world, args.index, args.captions, tape.rgb, tape.pcm}
    if args.reference:
        files.add(args.reference)
    minimum = sum(f.stat().st_size for f in files)
    # A single closed packet file and at most two derived model generations.
    # Bound any adaptive training chunk by its largest possible 100-record span.
    largest = max(packet_size(tape, 0, fit), packet_size(tape, train, count),
                  max(packet_size(tape, i, min(train, i + 100)) for i in range(train)))
    check(largest <= STAGE and minimum <= args.existing_bytes
          and args.existing_bytes + largest + 2 * SLOT + RESERVE < DISK,
          'insufficient disk budget')
    key = dict(pin=args.pin, binary=digest(args.world), metadata=tape.digest,
               media=[list(x) for x in tape._media], split=[fit, train, count],
               reference=digest(args.reference) if args.reference else None)
    if not args.continuation:
        out.mkdir(mode=0o700, exist_ok=False)
    lockfd = os.open(out / 'lock', os.O_WRONLY | os.O_NOFOLLOW |
                     (0 if args.continuation else os.O_CREAT | os.O_EXCL), 0o600)
    with os.fdopen(lockfd, 'wb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.continuation:
            with continuous.ordinary(out / 'current.json') as src:
                state = json.load(src)
            check(state['status'] == 'paused' and state['identity'] == key,
                  'only an intentional matching pause can resume')
            start, elapsed = state['next'], state['elapsed_ns']
            check(0 < start < train and 0 < elapsed < WALL * NS, 'invalid pause')
            previous = snapshot(out, start)
            check(previous.stat().st_size <= SLOT and digest(previous) == state['digest'],
                  'paused checkpoint changed')
            validate(state['info'], start, tape.ends[start], fit)
            state['status'] = 'running'
        else:
            previous = None
            start = elapsed = 0
            state = dict(identity=key, status='running', next=0, elapsed_ns=0, chunks=0,
                         stages=[], max_frames=tape.ends[train])
        commit(out, state)
        deadline = begin + WALL * NS - elapsed
        mark = begin
        end = min(deadline, mark + CHUNK * NS)
        if timed:
            arm(end)
        if args.reference:
            ref = worker(args.world, ['grow', 'info', args.reference], end)
            check(ref.split()[:7] == ['CSWORLD8', 'revision', '1', 'sources_started',
                                     str(train), 'open', '0'], 'wrong reference boundary')
        if previous is not None:
            check(worker(args.world, ['jepa', 'info', previous], end) == state['info'],
                  'pause reload mismatch')

        while True:
            end = min(deadline, mark + CHUNK * NS)
            if timed:
                arm(end)
            if previous is None:
                op, stop, cursor = 'fit', fit, 0
            elif start < train:
                op = 'resume'
                cursor = stop = boundary(tape, start, train, state['max_frames'])
            else:
                op, stop, cursor = 'compare', count, train
            frames = tape.ends[stop] - tape.ends[start]
            expected = packet_size(tape, start, stop)
            check(expected <= largest and shutil.disk_usage(out).free > expected + SLOT + RESERVE,
                  'low free space')
            fresh = snapshot(out, cursor)
            command = ['jepa', op]
            if previous is not None:
                check(digest(previous) == state['digest'], 'model changed')
                command.append(previous)
            if op != 'compare':
                check(not fresh.exists() and not fresh.is_symlink(), 'output already exists')
                command.append(fresh)
            # A clean EOF after a producer failure must never reach the learner.
            with tempfile.NamedTemporaryFile(dir=out) as data:
                emit(tape, start, stop, data)
                data.flush()
                check(data.tell() == expected and os.fstat(data.fileno()).st_size == expected,
                      'incomplete packet stage')
                command.append(data.name)
                if op == 'compare' and args.reference:
                    command.append(args.reference)
                result = worker(args.world, command, end)
            if op == 'compare':
                check(result.split()[:4] == ['CSJEPA1', 'comparison', 'records', str(count-train)]
                      and digest(previous) == state['digest'],
                      'frozen comparison failed')
                if args.reference:
                    check(digest(args.reference) == key['reference'], 'reference changed')
                state['comparison'] = result
            else:
                validate(result, cursor, tape.ends[cursor], fit)
                check(0 < fresh.stat().st_size <= SLOT and not fresh.is_symlink(), 'snapshot size')
                restored = worker(args.world, ['jepa', 'info', fresh], end)
                check(restored == result, 'reload mismatch')
                state.update(info=restored, digest=digest(fresh), model_bytes=fresh.stat().st_size,
                             next=cursor, next_frame=tape.ends[cursor])
            stamp = now()
            check(stamp < end, 'stage deadline exceeded')
            took = stamp - mark
            used = elapsed + stamp - begin
            state['stages'].append([op, start, stop, frames, took])
            status = 'complete' if op == 'compare' else 'running'
            if op == 'resume':
                state['chunks'] += 1
                if not start:
                    # Reserve 50% on remaining predictor work. The frozen
                    # reference uses a different kernel. Budget its full
                    # stage, independent of predictor throughput.
                    remaining = tape.ends[train] - tape.ends[stop]
                    projected = used + (3 * remaining * took + 2*frames - 1) // (2*frames)
                    projected += CHUNK * NS
                    state['projected_s'] = (projected + NS - 1) // NS
                state['max_frames'] = max(1, frames * 720 * NS // max(1, took))
            if status == 'running' and (state.get('projected_s', 0) >= WALL
                                        or used + CHUNK * NS >= WALL * NS):
                status = 'time_stop'
            if (status == 'running' and op == 'resume' and cursor < train
                    and args.pause_after and state['chunks'] >= args.pause_after):
                status = 'paused'
            peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
            state.update(status=status, elapsed_ns=used,
                         peak_worker_kib=max(state.get('peak_worker_kib', 0), peak))
            commit(out, state)
            if previous is not None and op != 'compare':
                # A verified, durable successor exists. Rotate only the
                # runner's derivative, never an input or a reference.
                previous.unlink()
            print(status, op, 'verified', cursor, 'elapsed_s', used // NS,
                  'estimate_s', state.get('projected_s', 'pending'), flush=True)
            if status != 'running':
                return state
            previous, start, mark = fresh, cursor, stamp


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    for name in ('world', 'tape', 'index', 'captions', 'out'):
        p.add_argument('--' + name, required=True, type=Path)
    p.add_argument('--pin', required=True)
    p.add_argument('--existing-bytes', required=True, type=int)
    p.add_argument('--reference', type=Path)
    p.add_argument('--pause-after', type=int, default=0, help='total predictor chunks')
    p.add_argument('--continue', action='store_true', dest='continuation')
    args = p.parse_args()
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    resource.setrlimit(resource.RLIMIT_AS, (GIB if soft == -1 else min(soft, GIB), hard))
    begin = now()
    signal.signal(signal.SIGALRM, expired)
    signal.alarm(CHUNK)
    try:
        check(args.pause_after >= 0, 'invalid pause')
        check(len(args.pin) == 40 and all(c in '0123456789abcdef' for c in args.pin),
              'expected full source revision')
        check(subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True,
                                      stderr=subprocess.DEVNULL).strip() == args.pin,
              'wrong build pin')
        state = run(args, continuous.Tape(args.tape, args.index, args.captions,
                                          caption_cuts=CAPTION_CUTS), begin=begin)
        return 1 if state['status'] == 'time_stop' else 0
    except Exception:
        # Never print a private command, file path, index entry or traceback.
        print('JEPA stopped. Preserve the last verified model and cursor. No retry.', file=sys.stderr)
        return 1
    finally:
        signal.alarm(0)


if __name__ == '__main__':
    sys.exit(main())
