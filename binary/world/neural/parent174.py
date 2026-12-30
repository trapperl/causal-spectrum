"""Read-only bridge from the completed local paired 173 run into 174."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path

if __package__:
    from . import data, guard
else:
    import data, guard


PIN173 = '771e6668daed73d8704cc97536ddb8ed23282f1d'
TRAIN, COUNT = 1200, 1600
check = guard.check


def _paths(args, tape):
    folder = Path(args.parent).absolute()
    out = Path(args.out).absolute()
    check(folder == guard.RUNS/'173-paired' and out == guard.RUNS/'174-paired')
    check(not out.is_symlink() and not folder.is_symlink()
          and not any(p.is_symlink() for p in folder.parents))
    check(folder.is_dir() and folder.stat().st_mode & 0o077 == 0
          and folder.stat().st_uid == os.getuid())
    check(args.device == 'cuda' and not getattr(args, 'tail', False) and args.pin != PIN173)
    check(len(tape) == COUNT and len(tape.ends) == COUNT+1 and tape.ends[0] == 0
          and tape.ends[-1] == 647511 and data.CUTS == (128, TRAIN))
    return folder, out


def _private(path):
    size = guard._ordinary(path)
    st = path.stat()
    check(st.st_uid == os.getuid() and st.st_nlink == 1 and st.st_mode & 0o077 == 0)
    return size


def _manifest(folder, tape, noise):
    current = folder/'current.json'
    check(0 < _private(current) <= guard.MIB)
    raw = current.read_bytes()
    state = json.loads(raw)
    noise_digest = guard._digest(noise)
    identity = dict(pin=PIN173, gpu=True, tape=tape.digest + ':' + noise_digest)
    check(state['status'] == 'complete' and state['identity'] == identity
          and state['identity']['gpu'] is True)
    gen = state['generation']
    check(type(gen) is int and gen > 0)
    model = folder/f'model-{gen:06d}.pt'
    check(0 < _private(model) <= guard.SLOT)
    cursor = state['cursor']
    check(cursor['train_count'] == TRAIN and cursor['group'] == 0 and cursor['seed'] == 173
          and cursor['reason'] in ('plateau', 'pass_limit', 'time_budget')
          and type(cursor['passes']) is int and cursor['passes'] > 0
          and len(cursor['curve']) == cursor['passes'])
    preserve = {model: state['digest'], current: hashlib.sha256(raw).hexdigest(), noise: noise_digest}
    return model, cursor, preserve


def _paired():
    # Keep the file and cursor checks testable without any Torch installation.
    if __package__:
        from . import paired
    else:
        import paired
    return paired


def _read(stream, noise, tape, cursor):
    paired = _paired()
    paired.torch.set_num_threads(1)
    epoch = cursor['passes']
    steps = paired.steps(epoch, 0, TRAIN)
    check(cursor['updates'] == [steps, steps])
    for i, row in enumerate(cursor['curve'], 1):
        check(row['pass'] == i and row['steps_per_model'] == paired.steps(i, 0, TRAIN)
              and all(row[key]['records'] == COUNT-TRAIN for key in ('reference', 'enhanced')))
    check(paired.verify(stream, noise, PIN173, epoch, 0, TRAIN))
    stream.seek(0)
    obj = paired.train.load(stream)
    check(obj['training_digest'] == tape.digest and obj['pin'] == PIN173
          and obj['train_count'] == TRAIN and obj['epoch'] == epoch and obj['group'] == 0
          and obj['curve'] == cursor['curve'] and obj['versions'] == cursor['versions']
          and len(obj['arms']) == 2)
    for idx, arm in enumerate(obj['arms']):
        check(arm['paired'] is True and arm['stats']['enhanced'] is bool(idx)
              and arm['stats']['updates'] == steps)
    return obj


@contextmanager
def parent(args, tape):
    """Hold the source lock for the entire child run, including a manual resume."""
    folder, _ = _paths(args, tape)
    noise = Path(args.noise).absolute()
    _private(folder/'lock')
    with data.continuous.ordinary(folder/'lock') as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        model, cursor, preserve = _manifest(folder, tape, noise)
        digest = preserve[model]
        with data.continuous.ordinary(model) as stream:
            # Hash the same descriptor supplied to the weights-only loader.
            check(hashlib.file_digest(stream, 'sha256').hexdigest() == digest)
            stream.seek(0)
            obj = _read(stream, noise, tape, cursor)
        try:
            yield obj, digest
        finally:
            for path, expected in preserve.items():
                check(guard._digest(path) == expected)


def job(args, tape, digest):
    """Construct the writable guard inside parent(), never on the source path."""
    folder, out = _paths(args, tape)
    noise = Path(args.noise).absolute()
    model, _, preserve = _manifest(folder, tape, noise)
    check(digest == preserve[model])
    identity = ':'.join((digest, tape.digest, preserve[noise]))
    inputs = [Path(p).absolute() for p in (tape.rgb, tape.pcm, args.index, args.captions)]
    inputs.extend(folder.iterdir())
    return guard.Guard(out, args.pin, args.existing_bytes, identity, gpu=True,
                       continuation=args.continuation, inputs=inputs, preserve=preserve)
