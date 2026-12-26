"""Reserve the next complete games from new accounts, after the original cutoff."""
from argparse import ArgumentParser
from itertools import islice
from pathlib import Path
from hashlib import sha256
import json
from board_data import LINES, records, split


def players(tags):
    return {tags[name].casefold() for name in ('White', 'Black')}


def reserve(source, target):
    with source.open(encoding='utf-8-sig') as stream:
        old = list(records(islice(stream, LINES)))
        # records starts without partial headers. Skip the game crossing the boundary.
        later = list(records(islice(stream, 123000-LINES)))
    accounts = set().union(*(players(tags) for tags, _ in old))
    ids = {tags['Site'].split('/')[-1] for tags, _ in old}
    sequences = {' '.join(moves[:-1]) for _, moves in old}
    available = ((tags, moves) for tags, moves in later
                 if accounts.isdisjoint(players(tags)) and tags['Site'].split('/')[-1] not in ids
                 and ' '.join(moves[:-1]) not in sequences)
    groups, counts = split(available)
    games = groups['test']
    print(len(old), len(later), counts)
    assert len(games) == 256 and counts['players']['test'] == 512
    payload = (json.dumps(games, separators=(',', ':'))+'\n').encode()
    target.write_bytes(payload)
    print('New sample', len(games), 'games,', sum(len(g['san'].split()) for g in games),
          'moves, sha256', sha256(payload).hexdigest())


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('target', type=Path)
    reserve(**vars(parser.parse_args()))
