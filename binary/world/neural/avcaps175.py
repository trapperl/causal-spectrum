"""Prepare a private 175 recording list from the exact 173 AVCaps prefix.

--files is a separate, locally approved JSONL map of exactly 1,600 {id,file}
objects in the original index order. File names are exact ZIP member names
with --archive, otherwise paths relative to the output directory under runs/.
The mapping attests which original file owns each ID.
This stage reads metadata only. The training reader checks decoded length.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

if __package__:
    from . import data, data175, guard
    from .parent174 import COUNT, TRAIN, PIN173
else:
    import data, data175, guard
    from parent174 import COUNT, TRAIN, PIN173

check = guard.check


class ShortSource(ValueError):
    pass


def _bind(parent, digest, root):
    # Require the same private 173 source digest (including dense tape
    # timestamps), without opening weights or exposing the private digest.
    current = data175._path(parent, root)/'current.json'
    check(guard._ordinary(current) <= guard.MIB)
    with data.continuous.ordinary(current) as src:
        record = json.load(src)
    ident, cursor = record['identity'], record['cursor']
    check(record['status'] == 'complete' and ident['pin'] == PIN173 and ident['gpu'] is True
          and ident['tape'].partition(':')[0] == digest and ':' in ident['tape']
          and cursor['train_count'] == TRAIN and cursor['group'] == 0)


def _rows(tape, index, captions, files, parent, project_root):
    root = data175.input_root(project_root)
    private = guard.RUNS if project_root is None else root
    tape, index, captions = [data175._path(p, root) for p in (tape, index, captions)]
    files = data175._path(files, private)
    inputs = (index, captions, tape/'train.rgb', tape/'train.pcm', files)
    stamps = [data175._identity(p.stat(follow_symlinks=False)) for p in inputs]
    check(len(set(s[:2] for s in stamps)) == len(inputs))
    check(stamps[-1][2] <= COUNT * data175.MAX_LINE)
    prefix = data.Tape(tape, index, captions)
    check(len(prefix) == COUNT and prefix.ends[-1] == 647511 and data.CUTS == (128, TRAIN))
    if parent is not None:
        _bind(parent, prefix.digest, private)
    entries = data.continuous.records(index, COUNT)
    lines = []
    with data.continuous.ordinary(files) as src:
        for i, entry in enumerate(entries):
            raw = src.readline(data175.MAX_LINE+1)
            check(0 < len(raw) <= data175.MAX_LINE)
            item = json.loads(raw.decode('utf-8'), object_pairs_hook=data175._unique)
            check(type(item) is dict and set(item) == {'id', 'file'}
                  and type(item['id']) is type(entry['id']) and item['id'] == entry['id'])
            ticks = min(entry['frames'], data175.MAX_TICKS)
            train = i < TRAIN
            if ticks < (data175.MIN_TRAIN if train else data175.MIN_DEV):
                raise ShortSource
            row = dict(item, split='train' if train else 'dev', ticks=ticks,
                       caption=prefix.captions[i].decode('utf-8'))
            line = json.dumps(row, ensure_ascii=False, separators=(',', ':')).encode('utf-8') + b'\n'
            check(len(line) <= data175.MAX_LINE)
            lines.append(line)
        # Reject extra mapping data by size. Never inspect an extra row.
        check(src.tell() == stamps[-1][2])
    check(stamps == [data175._identity(p.stat(follow_symlinks=False)) for p in inputs])
    return b''.join(lines), {s[:2] for s in stamps}


def _validate(path, expected, forbidden, archive, project_root):
    stamp = data175._identity(path.stat(follow_symlinks=False))
    check(stamp[:2] not in forbidden and stamp[2] == len(expected)
          and path.stat().st_mode & 0o077 == 0)
    with data.continuous.ordinary(path) as src:
        check(src.read(len(expected)) == expected)
    # The actual reader checks every file, unique ID, inode, split and path.
    tape = data175.Tape(path, archive=archive, project_root=project_root)
    check(tape.train_count == TRAIN and len(tape) == COUNT)
    check(all(meta[:2] not in forbidden for _, meta, _, _ in tape._rows))
    check(stamp == data175._identity(path.stat(follow_symlinks=False)))
    return tape


def prepare(tape, index, captions, files, out, parent=None, archive=None, project_root=None):
    """Publish a validated new manifest without replacing any private file."""
    path = data175._path(out, guard.RUNS)
    check(not path.exists() and path.parent.is_dir())
    expected, forbidden = _rows(tape, index, captions, files, parent, project_root)
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        check(tmp.write(expected) == len(expected))
        tmp.flush()
        os.fsync(tmp.fileno())
        validated = _validate(Path(tmp.name), expected, forbidden, archive, project_root)
        os.link(tmp.name, path, follow_symlinks=False)
    result = _validate(path, expected, forbidden, archive, project_root)
    check(result.digest == validated.digest)
    return result


def verify(tape, index, captions, files, out, parent=None, archive=None, project_root=None):
    """Reconstruct the expected list and return the validated training view."""
    expected, forbidden = _rows(tape, index, captions, files, parent, project_root)
    return _validate(data175._path(out, guard.RUNS), expected, forbidden, archive, project_root)


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(allow_abbrev=False)
    for key in ('tape', 'index', 'captions', 'files', 'out'):
        p.add_argument('--'+key, required=True, type=Path)
    p.add_argument('--parent', type=Path, help='bind the original 173 current.json tape identity')
    p.add_argument('--archive', type=Path, help='approved original ZIP, read-only')
    p.add_argument('--project-root', type=Path, help='common local project root for read-only inputs')
    p.add_argument('--verify', action='store_true', help='check an existing manifest read-only')
    args = vars(p.parse_args())
    load = verify if args.pop('verify') else prepare
    try:
        result = load(**args)
    except ShortSource:
        sys.exit('AVCaps stopped. Indexed source below 55 training or 48 development ticks.')
    except (Exception, KeyboardInterrupt):
        sys.exit('AVCaps stopped. Check prefix, mapping, manifest and local file identities.')
    print('AVCaps manifest verified. Training', result.train_count,
          'development', len(result)-result.train_count, 'captioned', sum(map(bool, result.captions)),
          'media bytes', result.media_bytes, 'decoded recordings', 0)


if __name__ == '__main__':
    main()
