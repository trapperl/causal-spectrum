"""Prepare pinned training and separate evaluation texts. No downloads."""
import argparse
import json
from pathlib import Path
import subprocess


def prepare():
    here = Path(__file__).resolve().parent
    manifest = json.loads((here / 'corpus.json').read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--tree', type=Path, help="local copy of pinned files instead of Git")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    used = set()
    seen = set()
    for split in ('train', 'dev', 'test', 'ahead', 'events', 'blend', 'transfer', 'confirm'):
        part = manifest[split]
        buf = bytearray()
        for name in part['documents']:
            if args.tree:
                document = (args.tree / name).read_bytes()
            else:
                document = subprocess.check_output(
                    ['git', 'show', manifest['ref'] + ':' + name], cwd=here.parents[1])
            if not document or name in used or document in seen:
                raise ValueError('empty or duplicate document ' + name)
            used.add(name)
            seen.add(document)
            buf.extend(document)
            buf.extend(b'\n\n')
        path = args.output / (split + '.txt')
        path.write_bytes(buf)
        print(path, len(buf), 'bytes', part['starts'], 'starts', part['seed'], 'seed')


if __name__ == '__main__':
    prepare()
