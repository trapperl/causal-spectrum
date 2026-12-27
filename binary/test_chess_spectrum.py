"""Checks for the integer imitation player. Compile the rules helper first."""
import subprocess
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import chess_spectrum as c


class TestPlayer(unittest.TestCase):
    def test_rules(self):
        self.assertEqual(subprocess.check_output([str(c.REFEREE), 'perft']).strip(), b'197281')
        with c.Referee() as ref:
            _, menu = ref.inspect([])
            self.assertEqual(len(menu), 20)
            with self.assertRaises(ValueError):
                ref.inspect([c.packed('a1a8')])
            checkmate, moves = ref.inspect(list(map(c.packed, 'f2f3 e7e5 g2g4 d8h4'.split())))
            self.assertFalse(moves)
            self.assertTrue(checkmate[2])
            _, menu = ref.inspect(list(map(c.packed, 'e2e4 a7a6 e4e5 d7d5'.split())))
            self.assertEqual(menu[c.packed('e5d6')][1], (1, 1, 1))

    def test_coordinates(self):
        for text in ('a1b1', 'e7e8q', 'g8h8', 'b2a1n', 'a7a8b', 'a7a8r'):
            self.assertEqual(c.uci(c.packed(text)), text)

    def test_class_transfer_does_change_choice(self):
        # The same measured response for two different addresses. A learned
        # preference for a affects b only if they share the same class.
        a, b, d = ((i, 1, 0) for i in (10, 11, 12))
        def entry(address):
            return address, (1, 0, 1), (0, 0, 1, 0)
        train = {10: entry(a), 12: entry(d)}
        test = {9: entry((9, 1, 0)), 11: entry(b)}
        model, local = c.Player({a: 0, b: 0, d: 1}), c.Player({})
        for player in (model, local):
            player.learn(train, 10)
            self.assertIsNone(player.choose({}))
        self.assertEqual(model.choose(test), 11)
        self.assertEqual(local.choose(test), 9)
        self.assertEqual(Counter(c.shuffled(model.labels).values()), Counter(model.labels.values()))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'book'
            model.save(path)
            self.assertEqual(c.Player.load(path).choose(test), 11)

    def test_discovery_and_human_choice_are_separate(self):
        # No prefix exists before the first move, so changing just the
        # first target leaves all discovery rows identical.
        with c.Referee() as ref:
            def labels(first):
                games = [dict(id='one', moves=[c.packed(first)])]
                return c.discover(ref, games, set())[0]
            a, b = labels('e2e4'), labels('b1c3')
            self.assertEqual(a, b)
            self.assertLess(len(set(a.values())), len(a))
            self.assertEqual(a[(c.packed('e2e4'), 1, 0)], a[(c.packed('d2d4'), 1, 0)])
            self.assertNotEqual(a[(c.packed('e2e4'), 1, 0)], a[(c.packed('b1c3'), 2, 0)])


if __name__ == '__main__':
    unittest.main()
