"""Exercise the actual runner, including interruption, with disposable public fixtures."""
import argparse
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from continuous import Tape, RGB, PCM
from continue_train import run, snapshot, digest


def expect_error(fn):
    try:
        fn()
    except (ValueError, FileExistsError):
        return
    raise AssertionError('expected rejection')


def main(old, new, root):
    base = root / 'original.csw'
    single = b'BT' + struct.pack('<II', 1, 1) + b'xE'
    subprocess.run([old, 'grow', 'train', base, '-'], input=single*1600,
                   check=True, stdout=subprocess.DEVNULL)
    original = digest(base)
    count = 101
    index = root / 'index.json'
    captions = root / 'train.json'
    index.write_text(json.dumps([dict(id=i, first=i, frames=1) for i in range(count)]))
    captions.write_text(json.dumps(dict(clips=[dict(id=i, av=['x', f't{i}']) for i in range(count)])))
    (root / 'train.rgb').write_bytes(bytes(RGB * count))
    (root / 'train.pcm').write_bytes(bytes(PCM * count))
    tape = Tape(root, index, captions, count=count, frames=count)
    args = argparse.Namespace(world=new, pin='a'*40, base=base, out=root/'save',
                              index=index, captions=captions, continuation=False,
                              existing_bytes=19_000_000_000, pause_after=1)
    def work():
        return run(args, tape, base_size=base.stat().st_size)
    first = work()
    assert first['status'] == 'paused' and first['next'] == 100
    expect_error(work)
    args.continuation = True
    args.pause_after = 0
    args.pin = 'b'*40
    expect_error(work)
    args.pin = 'a'*40
    state = work()
    assert state['status'] == 'complete' and state['next'] == count
    assert state['info']['series_resets'] == 1
    assert not snapshot(args.out, 100).exists()
    expect_error(work)
    data = io.BytesIO()
    tape.emit(0, count, data)
    single = root / 'direct.csw'
    subprocess.run([new, 'grow', 'resume-series', base, single, '-'], input=data.getvalue(),
                   check=True, stdout=subprocess.DEVNULL)
    assert digest(single) == state['digest'] == digest(snapshot(args.out, count))
    assert digest(base) == original
    args.out = root/'broken'
    args.continuation = False
    args.existing_bytes = 20_000_000_000
    expect_error(work)
    args.existing_bytes = 19_000_000_000

    def partial(start, stop, out):
        out.write(b'BE')  # clean EOF, short producer
    tape.emit = partial
    expect_error(work)
    assert not list(args.out.glob('*.csw'))
    assert json.loads((args.out/'current.json').read_text())['next'] == 0
    assert digest(base) == original


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit('usage: python3 -B test_continuation.py OLD_WORLD NEW_WORLD')
    scratch = Path(__file__).resolve().parents[3] / 'runs'
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as location:
        main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(location))
    print('continuation runner fixtures passed')
