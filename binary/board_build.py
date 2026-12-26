"""Package two trained players, held-out games and a chessboard for offline play."""
from argparse import ArgumentParser
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
OUT = HERE.parent/'results/spectrum/board'


def load_book(source):
    model, watch, scores = [json.loads((source/f'{key}.json').read_bytes())
                            for key in ('model', 'watch', 'scores')]
    games = watch['games']
    if not games or len({g['id'] for g in games}) != len(games):
        raise ValueError('Expected distinct games for replay')
    for game in games:
        if not game['moves'] or any(not re.fullmatch('[a-h][1-8][a-h][1-8][qrbn]?', m)
                                    for m in game['moves']):
            raise ValueError('Expected a complete sequence of UCI coordinates')
        if game['result'] not in ('1-0', '0-1', '1/2-1/2', '*'):
            raise ValueError('Unknown game result')
    summary = scores['summary']
    for total, parts in [('observations', ('watchCorrect', 'practiceCorrect')),
                         ('scoredGames', ('watchPoints', 'practicePoints'))]:
        if summary[total] <= 0 or any(not 0 <= summary[k] <= summary[total] for k in parts):
            raise ValueError('Inconsistent score totals')
    return dict(model=model, games=games, summary=summary)


def build(source=OUT):
    page = (HERE/'board_lab.html.in').read_text(encoding='utf-8')
    data = json.dumps(load_book(source), separators=(',', ':'), allow_nan=False)
    scripts = [(HERE/name).read_text(encoding='utf-8')
               for name in ('board_rules.js', 'board_model.js')]
    for script in scripts:
        if '</script' in script.lower():
            raise ValueError('Unsafe inline script')
    for marker, text in zip(('/* RULES */', '/* PLAYER */', '/* BOOK */'),
                            [*scripts, data.replace('<', r'\u003c')], strict=True):
        if page.count(marker) != 1:
            raise ValueError('Unexpected template')
        page = page.replace(marker, text)
    return page


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('html', type=Path)
    parser.add_argument('--source', type=Path, default=OUT)
    args = parser.parse_args()
    args.html.write_text(build(args.source), encoding='utf-8')
