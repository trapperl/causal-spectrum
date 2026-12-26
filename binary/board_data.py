"""Prepare complete standard Lichess records without retaining account names."""
from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

LINES = 106000
SIZES = {'test': 256, 'dev': 64}
SOURCE = ('https://raw.githubusercontent.com/EloiGomez/chess-rating-predictor/'
          'b15dea564a4a8b52b9ef3451e61027ac2f0b8d33/data/raw/lichess_sample.pgn')


def records(lines):
    tags = {}
    for raw in lines:
        line = raw.strip()
        if line.startswith('['):
            field, value = line[1:-1].split(' ', 1)
            if field == 'Event':
                tags = {}
            tags[field] = value.strip('"')
        elif line and tags and line not in ('1-0','0-1','1/2-1/2','*'):
            clean = re.sub(r'\{[^}]*\}', '', line)
            moves = re.sub(r'\d+\.+|\$\d+', '', clean).split()
            yield tags, moves
            tags = {}


def split(items):
    groups = {k: [] for k in (*SIZES, 'train')}
    accounts = {k: set() for k in groups}
    seen_moves, seen_ids = set(), set()
    counts = Counter()
    for tags, moves in items:
        counts['records'] += 1
        if 'BOT' in (tags.get('WhiteTitle'), tags.get('BlackTitle')):
            counts['bot'] += 1
            continue
        if tags.get('Termination') != 'Normal' or tags.get('Variant', 'Standard') != 'Standard':
            counts['other'] += 1
            continue
        if len(moves) < 17 or moves[-1] != tags['Result'] or not re.fullmatch('1-0|0-1|1/2-1/2', moves[-1]):
            counts['short_or_incomplete'] += 1
            continue
        pair = {tags[k].casefold() for k in ('White','Black')}
        key = tags['Site'].split('/')[-1]
        san = ' '.join(moves[:-1])
        if key in seen_ids or san in seen_moves:
            counts['duplicate'] += 1
            continue
        seen_ids.add(key)
        seen_moves.add(san)
        group = next((k for k, n in SIZES.items() if len(groups[k]) < n), 'train')
        if any(pair & accounts[k] for k in SIZES):
            counts['player_overlap'] += 1
            continue
        accounts[group].update(pair)
        groups[group].append(dict(id=key, whiteElo=int(tags['WhiteElo']),
                                  blackElo=int(tags['BlackElo']), result=moves[-1], san=san))
    assert all(accounts[x].isdisjoint(accounts[y]) for x in groups for y in groups if x != y)
    return groups, {**counts, 'players': {k:len(v) for k,v in accounts.items()}}


def prepare(path, out):
    from itertools import islice
    with path.open(encoding='utf-8-sig') as source:
        groups, summary = split(records(islice(source, LINES)))
    if any(len(groups[k]) != n for k,n in SIZES.items()) or not groups['train']:
        raise ValueError('Not enough games. Use the pinned sample from '+SOURCE)
    out.mkdir(parents=True, exist_ok=True)
    for group, rows in groups.items():
        data = (json.dumps(rows, separators=(',', ':'))+'\n').encode()
        (out/(group+'.json')).write_bytes(data)
        summary[group] = dict(games=len(rows), plies=sum(len(r['san'].split()) for r in rows),
                              sha256=hashlib.sha256(data).hexdigest())
    (out/'split.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('pgn', type=Path)
    ap.add_argument('out', type=Path)
    args = ap.parse_args()
    prepare(args.pgn, args.out)
