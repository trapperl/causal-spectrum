import json
import unittest
from unittest.mock import patch

import practice_chess as game
import rook_selfplay as live


class RookSelfPlay(unittest.TestCase):
    def test_check_starts_are_distinct_and_never_used_for_practice(self):
        original = {game.key(*s) for s in game.evaluation_set()}
        check = list(live.additional_starts())
        other = {game.key(*s) for s in check}
        self.assertEqual(len(other), 152)
        self.assertEqual(len(check), len(other))
        self.assertTrue(original.isdisjoint(other))
        self.assertTrue(all(game.reserved(s) for s in check))

    def test_frozen_players_replay_original_game(self):
        player = live.Player()
        for start in list(game.evaluation_set())[:12]:
            outcome, _, moves = game.play(start, {})
            self.assertEqual(player.play(start), dict(outcome=outcome, moves=moves))

    def test_policies_use_learned_evidence(self):
        # Black can be drawn away from its empty-memory central escape by
        # successes in a different continuation.
        w, r, b = 0, 1, 36
        primary = game.reply(w, r, b)
        self.assertEqual(live.defend(w, r, b, {}, None), primary)
        options = [j for j in game.black(w, r, b) if j != primary]
        best = max(options, key=lambda j: game.EDGE[j])
        evidence = {game.key(w, r, best): [10, 0], game.key(w, r, primary): [0, 10]}
        self.assertEqual(live.defend(w, r, b, evidence, None), best)
        self.assertEqual(live.defend(0, 36, 35, {}, None), 36)

    def test_both_update_from_same_episode_only_after_reward(self):
        p = live.Player()
        with patch.object(live, 'episode', return_value=('mate', [17, 41, 55], [6, 9], [])):
            p.train(1)
        self.assertEqual(p.white, {17: 2, 41: 1, 55: 0})
        self.assertEqual(p.black, {6: [0, 1], 9: [0, 1]})
        with patch.object(live, 'episode', return_value=('limit', [79], [6, 6], [])):
            p.train(1)
        self.assertNotIn(79, p.white)
        self.assertEqual(p.black[6], [2, 1])
        old = p.snapshot()
        with patch.object(live, 'episode', return_value=('reserved', [80], [81], [])):
            p.train(1)
        self.assertEqual(p.snapshot(), dict(old, games=3, discarded=1))

    def test_resume_matches_unsplit_and_evaluation_is_read_only(self):
        player = live.Player()
        player.train(19)
        checkpoint = player.snapshot()
        resumed = live.Player.restore(json.loads(json.dumps(checkpoint)))
        resumed.train(45)
        complete = live.Player()
        complete.train(64)
        self.assertEqual(resumed.snapshot(), complete.snapshot())
        self.assertTrue(complete.white and complete.black)
        self.assertTrue(all(k % 71 for k in complete.black))
        self.assertEqual(checkpoint, player.snapshot())
        before = complete.snapshot()
        with patch.object(game, 'evaluation_set', return_value=list(game.evaluation_set())[:4]):
            row = complete.report()
        self.assertEqual(row['games'], 64)
        self.assertEqual(complete.snapshot(), before)
        with self.assertRaises(ValueError):
            live.Player.restore(dict(before, format='rook-v1'))
        with self.assertRaises(ValueError):
            complete.train(-1)

    def test_real_games_change_both_players(self):
        current = live.Player()
        current.train(128)
        group = list(game.evaluation_set())[:32]
        self.assertTrue(any(current.play(s, True, False) != current.play(s, False, False)
                            for s in group))
        self.assertTrue(any(current.play(s, False, True) != current.play(s, False, False)
                            for s in group))


if __name__ == '__main__':
    unittest.main()
