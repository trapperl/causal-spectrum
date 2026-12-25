"""Export the live chess player and saved practice checkpoints as offline HTML."""
import argparse
import json
from pathlib import Path

from practice_chess import LIMIT, evaluation_set

DEFAULT = Path(__file__).resolve().parents[1]/'results/spectrum/practice/replay.json'


def build(record, destination):
    tests = list(evaluation_set())
    if not record['stages']:
        raise ValueError('Need at least one saved checkpoint')
    if record['limit'] != LIMIT or record['starts'] != len(tests):
        raise ValueError('Incompatible scoring conditions')
    data = json.dumps(dict(record, tests=tests), separators=(',', ':'),
                      allow_nan=False).replace('<', r'\u003c')
    template = Path(__file__).with_suffix('.html.in').read_text(encoding='utf-8')
    engine = Path(__file__).with_name('practice_engine.js').read_text(encoding='utf-8')
    html = template.replace('/* ENGINE */', engine).replace('/* PRACTICE */', data)
    Path(destination).write_text(html, encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--source', type=Path, default=DEFAULT)
    args = parser.parse_args()
    build(json.loads(args.source.read_text(encoding='utf-8')), args.destination)
