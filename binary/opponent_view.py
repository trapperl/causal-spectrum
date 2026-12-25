"""Bundle the hidden-defender chess lab for offline use."""
import argparse
import json
from pathlib import Path

from opponent_model import CONFIRM, FORMAT, FREEZE, MAX_GAMES
from practice_chess import LIMIT, evaluation_set

DEFAULT = Path(__file__).resolve().parents[1]/'results/spectrum/opponents/start.json'


def build(snapshot, destination):
    if snapshot.get('format') != FORMAT:
        raise ValueError('Expected a hidden-defender memory')
    source = Path(__file__)
    template = source.with_suffix('.html.in').read_text(encoding='utf-8')
    data = dict(initial=snapshot, starts=list(evaluation_set()), limit=LIMIT,
                freeze=FREEZE, confirmAt=CONFIRM, maxGames=MAX_GAMES)
    encoded = json.dumps(data, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    for name in ('practice_engine', 'opponent_engine'):
        engine = source.with_name(name+'.js').read_text(encoding='utf-8')
        template = template.replace('/* '+name+' */', engine)
    html = template.replace('/* DATA */', encoded)
    Path(destination).write_text(html, encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--source', type=Path, default=DEFAULT)
    args = parser.parse_args()
    build(json.loads(args.source.read_text(encoding='utf-8')), args.destination)
