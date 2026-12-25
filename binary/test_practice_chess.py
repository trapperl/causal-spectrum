import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import practice_chess as game

ROOT = Path(__file__).resolve().parents[1] / 'results/spectrum/practice'


def sq(name):
    return ord(name[0])-ord('a') + 8*(int(name[1])-1)


class RookPractice(unittest.TestCase):
    def test_checks_and_blocker(self):
        wk, rook, bk = map(sq, ['a3', 'a1', 'a8'])
        self.assertFalse(game.checked(wk, rook, bk))
        self.assertTrue(game.checked(sq('b3'), rook, bk))
        moves = set(game.white(wk, rook, bk))
        self.assertIn((wk, sq('a2'), bk), moves)
        self.assertNotIn((wk, sq('a4'), bk), moves)
        self.assertTrue(all(game.distance(a, b) > 1 for a, _, b in moves))

    def test_mate_stalemate_and_rook_capture(self):
        # A rook on h8 checks along the entire eighth rank. Kb6 covers a7/b7.
        mate = tuple(map(sq, ['b6', 'h8', 'a8']))
        self.assertEqual(game.examine(*mate), -1)
        self.assertEqual(game.examine(*map(sq, ['c6', 'b7', 'a8'])), -2)
        self.assertEqual(game.examine(*map(sq, ['d6', 'b7', 'a8'])), -3)
        self.assertEqual(game.reply(*map(sq, ['d6', 'b7', 'a8'])), sq('b7'))
        self.assertNotIn(sq('b7'), game.black(*map(sq, ['c6', 'b7', 'a8'])))
        outcome, _, moves = game.play(tuple(map(sq, ['b6', 'h1', 'a8'])), {})
        self.assertEqual((outcome, moves), ('mate', ['h1h8']))

    def test_holdouts_and_symmetry(self):
        starts = list(game.evaluation_set())
        self.assertEqual(len({game.key(*s) for s in starts}), game.TEST_COUNT)
        for state in starts:
            self.assertTrue(game.reserved(state))
            self.assertFalse(game.checked(*state))
            for m in game.TRANSFORM:
                self.assertEqual(game.key(*state), game.key(*(m[i] for i in state)))
        with patch.object(game, 'choose', side_effect=AssertionError):
            self.assertEqual(game.play(starts[0], {}, game.random.Random(0)),
                             ('reserved', [], []))

    def test_resume_and_no_evaluation_updates(self):
        one = game.Player()
        for _ in range(16):
            one.practice()
            one.practice(True)
        with TemporaryDirectory() as temp:
            file = Path(temp)/'model.json'
            one.save(file)
            two = game.Player.load(file)
        self.assertEqual(one, two)
        for s in list(game.evaluation_set())[:5]:
            game.play(s, one.costs)
            game.play(s, one.other_costs, alternative=True)
        self.assertEqual(one, two)
        old = one.costs.copy()
        for _ in range(32):
            one.practice(True)
            two.practice(True)
        self.assertEqual(old, one.costs)
        self.assertEqual(one, two)

    def test_recorded_line_legality_and_reload(self):
        record = json.loads((ROOT/'replay.json').read_text())
        for stage in record['stages']:
            w, r, b = record['start']
            for i, move in enumerate(stage['moves']):
                src, dst = sq(move[:2]), sq(move[2:])
                if i % 2:
                    self.assertEqual(src, b)
                    self.assertIn(dst, game.black(w, r, b))
                    b = dst
                else:
                    self.assertIn(src, (w, r))
                    nxt = (dst, r, b) if src == w else (w, dst, b)
                    self.assertIn(nxt, game.white(w, r, b))
                    w, r, b = nxt
            if stage['outcome'] == 'mate':
                self.assertTrue(game.checked(w, r, b))
                self.assertFalse(list(game.black(w, r, b)))
        player = game.Player.load(ROOT/'player.json')
        lat = record['stages'][-1]
        self.assertEqual((player.games, player.other_games), (lat['games'],)*2)
        self.assertEqual(len(player.costs), lat['positions'])
        self.assertEqual(len(player.other_costs), lat['other_positions'])
        self.assertEqual(game.play(tuple(record['start']), player.costs)[2], lat['moves'])
        for other, memory, field in [(False, player.costs, 'wins'),
                                     (True, player.costs, 'other_wins'),
                                     (True, player.other_costs, 'practiced_other_wins')]:
            total = sum(game.play(s, memory, alternative=other)[0] == 'mate'
                        for s in game.evaluation_set())
            self.assertEqual(total, lat[field])


if __name__ == '__main__':
    unittest.main()
