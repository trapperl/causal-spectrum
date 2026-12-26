"""Bundle the integer chess player, referee and recorded games for offline play."""
from argparse import ArgumentParser
from csv import DictReader
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent/'results/spectrum'
OUT = ROOT/'echo'


def reject_number(token):
    raise ValueError(f'Non-integer in model: {token}')


def uci(move):
    def square(i):
        return 'abcdefgh'[i & 7] + '12345678'[(i >> 3) & 7]
    if move >> 12 not in (0, 2, 3, 4, 5):
        raise ValueError('Unexpected promotion code')
    return square(move) + square(move >> 6) + ('', '', 'n', 'b', 'r', 'q')[move >> 12]


def direct_games(source, scores):
    """Record the extra two games from move one, outside the opening suite."""
    log = json.loads((source/'games-practice.json').read_bytes())
    if log['modelHash'] != scores['modelHash']:
        raise ValueError('Mismatched game ledger')
    matches = [g for g in log['games'] if g['opponent'] == 'practice']
    row = scores['summaries']['practice']['practice']
    counts = [row[key] for key in ('wins', 'draws', 'losses')]
    results = [g['winner']*g['side'] for g in matches]
    if (counts != [results.count(result) for result in (1, 0, -1)] or
            len(results) != len(scores['starts']['selected'])*2):
        raise ValueError('Mismatched direct results')
    standard = [g for g in log['full'] if g['opponent'] == 'practice']
    if sorted(g['side'] for g in standard) != [-1, 1]:
        raise ValueError('Expected a game in each color')
    labels = {1: '1-0', 0: '1/2-1/2', -1: '0-1'}
    replays = [dict(side=g['side'], result=labels[g['winner']], moves=list(map(uci, g['moves'])))
               for g in sorted(standard, key=lambda g: -g['side'])]
    return counts, replays


def attach_clocks(source, games, scores):
    """Carry pre-move forecasts separately. Never pass clock labels to the player."""
    for index, game in enumerate(games):
        record = scores['perGame'][index]
        if game['id'] != record['id'] or len(game['moves']) != record['n']:
            raise ValueError('Mismatched replay order')
        game['timing'] = {}
    with (source/'replay.tsv').open(newline='') as stream:
        for row in DictReader(stream, delimiter='\t'):
            index, ply, target, clock, joint = (int(row[k]) for k in
                                                 ('game', 'ply', 'y', 'clock', 'joint'))
            if not (0 <= index < len(games) and 2 <= ply < len(games[index]['moves']) and
                    target in (0, 1) and 0 <= clock <= 65536 and 0 <= joint <= 65536):
                raise ValueError('Invalid clock forecast')
            timing = games[index]['timing']
            if ply in timing:
                raise ValueError('Duplicate clock forecast')
            timing[ply] = [clock, joint, target]
    if not any(game['timing'] for game in games):
        raise ValueError('Missing timing records')


def comparison(summary):
    """Only scores enter the old-vs-new table. Encode half points as integers."""
    rows = []
    for stage in ('watch', 'practice'):
        correct = summary[stage+'Correct']
        doubled = summary[stage+'Points']*2
        if not 0 <= correct <= summary['observations'] or not (
                0 <= doubled <= 2*summary['scoredGames'] and doubled == int(doubled)):
            raise ValueError('Invalid scores')
        rows.append([correct, int(doubled)])
    return rows


def load_book(source):
    raw = (source/'model.json').read_bytes()
    model = json.loads(raw, parse_float=reject_number, parse_constant=reject_number)
    if not (type(model) is list and model and all(
            type(table) is list and all(type(row) is list and all(type(v) is int for v in row)
                                        for row in table) for table in model)):
        raise ValueError('Expected integer checkpoint tables')
    scores = json.loads((source/'scores.json').read_bytes(), parse_float=Decimal)
    if scores['modelHash'] != sha256(raw).hexdigest():
        raise ValueError('Mismatched checkpoint and scores')
    old = json.loads((ROOT/'board/scores.json').read_bytes(), parse_float=Decimal)
    if (scores['opponentHash'] != old['modelHash'] or
            scores['starts']['selected'] != old['starts']['selected']):
        raise ValueError('Expected the same opponents and openings')
    summary = scores['summary']
    totals = {k: summary[k] for k in ('trained', 'practice', 'observations', 'scoredGames')}
    if not all(v > 0 and v == old['summary'][k] for k, v in totals.items()):
        raise ValueError('Incompatible benchmark totals')
    actual = scores['forecast']['actual']
    if not (actual['n'] == totals['observations'] and
            0 <= actual['both'] <= min(actual['board'], actual['san']) and
            max(actual['board'], actual['san']) <= actual['n']):
        raise ValueError('Inconsistent forecast totals')
    games = json.loads((ROOT/'board/watch.json').read_bytes())['games']
    if not games or len({g['id'] for g in games}) != len(games):
        raise ValueError('Expected distinct games for replay')
    for game in games:
        if not game['moves'] or any(not re.fullmatch('[a-h][1-8][a-h][1-8][qrbn]?', m)
                                    for m in game['moves']):
            raise ValueError('Expected a complete sequence of UCI coordinates')
        if game['result'] not in ('1-0', '0-1', '1/2-1/2', '*'):
            raise ValueError('Unknown game result')
    attach_clocks(source, games, scores)
    counts, replays = direct_games(source, scores)
    # Preserve the exact text for the browser's BigInt reader.
    return dict(model=raw.decode('ascii'), games=games+replays, direct=counts,
                totals=totals, exact=actual['board'],
                echo=comparison(summary), previous=comparison(old['summary']))


def build(source=OUT):
    page = (HERE/'echo_lab.html.in').read_text(encoding='utf-8')
    data = json.dumps(load_book(source), separators=(',', ':'), allow_nan=False)
    scripts = [(HERE/name).read_text(encoding='utf-8')
               for name in ('board_rules.js', 'echo_model.js')]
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
