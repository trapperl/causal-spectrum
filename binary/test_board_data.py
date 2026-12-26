"""Check PGN filtering, guest separation and replayable manifests on tiny fixtures."""
from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import board_data as data


def fixture(num, **tags):
    fields = dict(Event='Rated', Site=f'https://lichess.org/example{num}',
                  White=f'PlayerA{num}', Black=f'PlayerB{num}', WhiteElo='1451',
                  BlackElo='1550', Termination='Normal', Result='1-0')
    fields.update(tags)
    moves = 'e4 e5 Nf3 Nc6 Bb5 a6 Ba4 Nf6 O-O Be7 Re1 b5 Bb3 d6 c3'.split()
    last = ['O-O', 'Rb8', 'Na5', 'Bb7', 'Be6', 'Bd7', 'Qd7', 'Ng4', 'h6'][num]
    return fields, moves + [last, fields['Result']]


@patch.object(data, 'SIZES', {'test': 1, 'dev': 1})
class Records(TestCase):
    def test_movetext(self):
        lines = ['[Event "Empty"]', '[BlackTitle "BOT"]', '1-0', '',
                 '[Event "Rated"]', '[Result "0-1"]', '',
                 '1. f3 { [%clk 0:04:45] } 1... e5 $1 2. g4 Qh4# 0-1', '',
                 '[Event "Truncated"]']
        self.assertEqual(list(data.records(lines)), [
            ({'Event': 'Rated', 'Result': '0-1'}, ['f3', 'e5', 'g4', 'Qh4#', '0-1'])])

    def test_keep_disjoint_players_and_games(self):
        rows = [fixture(0), fixture(1, Black='pLaYeRa0'), fixture(2),
                fixture(3, White='playerb2'), fixture(4),
                fixture(4, Site='https://lichess.org/duplicate'),
                fixture(5, Site='https://lichess.org/example0'),
                fixture(6, Black='PlayerA4')]
        parts, stats = data.split(rows)
        self.assertEqual({k: [r['id'] for r in v] for k, v in parts.items()},
                         {'test': ['example0'], 'dev': ['example2'],
                          'train': ['example4', 'example6']})
        self.assertEqual(stats['players'], {'test': 2, 'dev': 2, 'train': 3})
        self.assertEqual((stats['duplicate'], stats['player_overlap']), (2, 2))
        self.assertNotIn('Player', json.dumps(parts))
        self.assertEqual(parts['test'][0]['whiteElo'], 1451)

    def test_reject_bot_nonstandard_timeout_short_and_mismatched_outcomes(self):
        fields, moves = fixture(0)
        parts, stats = data.split([fixture(0, WhiteTitle='BOT'), fixture(0, BlackTitle='BOT'),
                                   fixture(0, Variant='Chess960'), fixture(0, Termination='Time forfeit'),
                                   (fields, moves[1:]), (fields, moves[:-1]+['0-1']),
                                   fixture(0, Result='*')])
        self.assertFalse(any(parts.values()))
        self.assertEqual((stats['bot'], stats['other'], stats['short_or_incomplete']), (2, 2, 3))

    def test_prepare_and_verify_manifest(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            path, out = Path(tmp)/'toy.pgn', Path(tmp)/'split'
            lines = []
            for num in range(3):
                fields, moves = fixture(num)
                lines.extend(f'[{key} "{v}"]' for key, v in fields.items())
                lines.extend(['', ' '.join(moves), ''])
            path.write_text('\n'.join(lines), encoding='utf-8-sig')
            with patch.object(data, 'LINES', 12), self.assertRaises(ValueError):
                data.prepare(path, out)
            data.prepare(path, out)
            report = json.loads((out/'split.json').read_bytes())
            for group in ('test', 'dev', 'train'):
                raw = (out/f'{group}.json').read_bytes()
                self.assertEqual(report[group], {'games': 1, 'plies': 16,
                                                 'sha256': hashlib.sha256(raw).hexdigest()})
                self.assertEqual(len(json.loads(raw)[0]['san'].split()), 16)
