"""Private, serial CSWORLD8 continuation. No downloads, public writes or retries."""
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

from continuous import Tape, COUNT, RGB, PCM, check, ordinary

BASE_SIZE = 454392407
GIB = 1 << 30
MIB = 1 << 20
DISK = 20_000_000_000
STAGE = 256 * MIB
WALL = 9 * 3600
CHUNK = 24 * 60
NS = 1_000_000_000
now = time.monotonic_ns


def digest(file):
    with ordinary(file) as src:
        return hashlib.file_digest(src, 'sha256').hexdigest()


def sync_manifest(folder, state):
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


def parse_info(data):
    result = {}
    group = None
    for line in data.decode('ascii').splitlines():
        parts = line.split()
        if line in ('all_training', 'v2_model', 'v2_raw_path'):
            group = line
            result[group] = {}
            continue
        if parts[0] == 'CSWORLD8':
            parts.pop(0)
        if parts[0] == 'channel':
            slot = result[group][parts[1]] = {}
            parts = parts[2:]
        else:
            slot = result
        check(len(parts) % 2 == 0, 'malformed information')
        for key, value in zip(parts[::2], parts[1::2]):
            check(key not in slot, 'duplicate information')
            slot[key] = int(value)
    return result


def worker(world, args, deadline, limit, packets=None):
    def limits():
        # The coordinator uses its own smaller soft limit. The child runs
        # alone, with no parallel model-sized process.
        for kind, size in ((resource.RLIMIT_AS, 10 * GIB), (resource.RLIMIT_FSIZE, limit)):
            _, hard = resource.getrlimit(kind)
            bound = size if hard == resource.RLIM_INFINITY else min(size, hard)
            resource.setrlimit(kind, (bound, bound))
    left = (deadline - now()) // NS
    check(left > 0, 'operation deadline')
    p = subprocess.run([world, 'grow', *args], stdin=packets or subprocess.DEVNULL,
                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True,
                       timeout=left, preexec_fn=limits)
    return parse_info(p.stdout)


def boundary(tape, start, max_frames):
    stop = start + 1
    while (stop < min(len(tape.captions), start + 100) and
           tape.ends[stop+1] - tape.ends[start] <= max_frames):
        stop += 1
    return stop


def validate(info, tape, stop):
    check(info['revision'] == 2 and info['sources_started'] == COUNT + stop
          and info['open'] == 0 and info['series_resets'] == 1
          and info['denied_updates'] == 0 and info['address_limit'] <= 10 * GIB,
          'invalid state after continuation')
    sizes = dict(I=tape.ends[stop] * RGB, S=tape.ends[stop] * PCM,
                 T=sum(map(len, tape.captions[:stop])), R=0)
    for group in ('v2_model', 'v2_raw_path'):
        for c, n in sizes.items():
            check(info[group][c]['bytes'] == n, 'unexpected byte count')


def snapshot(out, cursor):
    return out / f'continuous-{cursor:04d}.csw'


def run(args, tape, *, base_size=BASE_SIZE):
    """Tests inject hand-built tapes and files. CLI uses fixed 170 lineage."""
    begin = now()
    out = args.out
    count = len(tape.captions)
    runs = Path(__file__).resolve().parents[3] / 'runs'
    check(not runs.is_symlink() and not out.is_symlink() and runs in out.resolve().parents,
          'expected a new private directory under runs')
    check(args.base.stat().st_size == base_size, 'wrong original size')
    minimum = sum(p.stat().st_size for p in {args.base, args.world, args.index,
                                           args.captions, tape.rgb, tape.pcm})
    check(minimum <= args.existing_bytes < DISK, 'missing local disk accounting')
    # Include the entire existing footprint, both new generations, the
    # encoded input chunk, progress and a safety margin.
    allowance = DISK - args.existing_bytes - STAGE - 128 * MIB
    limit = min(8 * GIB, allowance // 2)
    check(limit >= base_size, 'insufficient slot allowance')
    key = dict(base=digest(args.base), binary=digest(args.world), metadata=tape.digest,
               media=[list(x) for x in tape._media], pin=args.pin)
    if not args.continuation:
        out.mkdir(mode=0o700, parents=True, exist_ok=False)
    with (out / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.continuation:
            with ordinary(out / 'current.json') as src:
                state = json.load(src)
            check(state['status'] == 'paused' and state['identity'] == key,
                  'resume requires a matching intentional pause')
            start = state['next']
            check(0 < start < count, 'bad cursor')
            previous = snapshot(out, start)
            check(digest(previous) == state['digest'] and previous.stat().st_size <= limit,
                  'checkpoint changed')
            validate(state['info'], tape, start)
            elapsed = state['elapsed_ns']
            state['status'] = 'running'
            sync_manifest(out, state)
        else:
            start = elapsed = 0
            previous = args.base
            original = worker(args.world, ['info', previous], begin + CHUNK * NS, limit)
            check(original['revision'] == 1 and original['sources_started'] == COUNT and
                  original['open'] == 0 and original['cutoff_x131072'] == 0 and
                  original['address_limit'] <= 10 * GIB, 'not the 170 training boundary')
            state = dict(identity=key, next=0, status='running', original=original,
                         elapsed_ns=0, max_frames=16000, chunks=[], peak_kib=original['process_peak_kib'])
            sync_manifest(out, state)
        deadline = begin + WALL * NS - elapsed
        mark = begin
        while start < count:
            end = min(deadline, mark + CHUNK * NS)
            stop = boundary(tape, start, state['max_frames'])
            fresh = snapshot(out, stop)
            frames = tape.ends[stop] - tape.ends[start]
            expected = frames * (RGB + PCM + 18) + sum(
                2 + (9 + len(s) if s else 0) for s in tape.captions[start:stop])
            check(expected <= STAGE and not fresh.exists(), 'bad chunk')
            check(shutil.disk_usage(out).free > limit + STAGE + 128 * MIB, 'disk reserve')
            # Never feed a learner from a producer that can fail after
            # sending a valid-looking short prefix. Close the staging file
            # before loading and validating the new snapshot.
            with tempfile.TemporaryFile(dir=out) as data:
                tape.emit(start, stop, data)
                check(data.tell() == expected, 'packet count')
                data.seek(0)
                op = 'resume-series' if not start else 'resume'
                trained = worker(args.world, [op, previous, fresh, '-'], end, limit, data)
            validate(trained, tape, stop)
            restored = worker(args.world, ['info', fresh], end, limit)
            validate(restored, tape, stop)
            peak = max(state['peak_kib'], trained.pop('process_peak_kib'),
                       restored.pop('process_peak_kib'))
            check(trained == restored, 'reload mismatch')
            checksum = digest(fresh)
            if stop == count:
                check(digest(args.base) == key['base'], 'original changed')
            stamp = now()
            check(stamp < end, 'save interval exceeded')
            took = stamp - mark
            used = elapsed + stamp - begin
            if not start:
                # Include verification, staging and I/O in the timed first
                # continuation. Keep its real progress even on a time stop.
                state['projected_s'] = (used * tape.ends[-1] * 5 + 4*frames*NS - 1) // (4*frames*NS)
            # Bound subsequent work to roughly twelve minutes per save.
            state['max_frames'] = max(1, min(42000, frames * 720 * NS // max(1, took)))
            state['chunks'].append([start, stop, frames, took, fresh.stat().st_size])
            status = 'complete' if stop == count else 'running'
            if status == 'running' and (state['projected_s'] >= WALL or used + CHUNK*NS >= WALL*NS):
                status = 'time_stop'
            if status == 'running' and args.pause_after and len(state['chunks']) >= args.pause_after:
                status = 'paused'
            state.update(status=status, next=stop, next_frame=tape.ends[stop], digest=checksum,
                         info=restored, peak_kib=peak, elapsed_ns=used)
            sync_manifest(out, state)
            # Only discard our own previous derivative after durable commit.
            # The read-only parent from 170 is never a rotation target.
            if start:
                previous.unlink()
            print(status, 'verified', stop, 'of', count, 'estimate_s', state['projected_s'], flush=True)
            if status != 'running':
                return state
            previous, start, mark = fresh, stop, stamp


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    for name in ('world', 'base', 'tape', 'index', 'captions', 'out'):
        p.add_argument('--' + name, required=True, type=Path)
    p.add_argument('--pin', required=True)
    p.add_argument('--existing-bytes', type=int, required=True)
    p.add_argument('--pause-after', type=int, default=0, help='pause after this many total chunks')
    p.add_argument('--continue', action='store_true', dest='continuation')
    args = p.parse_args()
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    resource.setrlimit(resource.RLIMIT_AS, (GIB if soft == -1 else min(soft, GIB), hard))
    signal.alarm(WALL + 60)
    try:
        check(len(args.pin) == 40 and all(c in '0123456789abcdef' for c in args.pin),
              'expected full source revision')
        check(subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True,
                                      stderr=subprocess.DEVNULL).strip() == args.pin, 'wrong build pin')
        run(args, Tape(args.tape, args.index, args.captions))
    except (OSError, subprocess.SubprocessError, ValueError, RuntimeError, KeyError,
            EOFError, OverflowError, MemoryError, TypeError):
        print('Continuation stopped. Retain the last verified cursor. No retry.', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
