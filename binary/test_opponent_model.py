"""Recognition and credit assignment from legal rook endgame replies."""
import json
from pathlib import Path
import unittest

import opponent_game as game
import opponent_model as model
import practice_chess as chess


# After Rb5+, Black can go to a1 (A) or a2 (B). After Kc3, B goes to a3
# instead of a1, allowing Ra5#. Both replies express the same preference.
FIRST = (11, 33, 1)
SECOND = (18, 33, 8)
MATE = (18, 32, 16)
HISTORY = [chess.key(*state) for state in (FIRST, SECOND, MATE)]


def practiced(dest=0):
    profile = model.Profile()
    for _ in range(3):
        profile.learn([model.comparisons(FIRST, dest)], [], False)
    return profile


def challenge(player):
    episode = model.Game(player)
    episode.observe(FIRST, 8)
    episode.observe(SECOND, 16)
    return episode


class OpponentModel(unittest.TestCase):
    def test_warm_matches_saved_practice_and_evaluation_is_read_only(self):
        path = Path(__file__).resolve().parents[1]/'results/spectrum/practice/player.json'
        saved = chess.Player.load(path)
        player = game.warm()
        self.assertEqual(player.profiles[0].costs, saved.costs)
        self.assertEqual(player.profiles[0].games, saved.games)
        self.assertEqual(player.games, 0)
        before = player.dumps()
        for start in chess.evaluation_set():
            game.play(start, 'B', player)
        self.assertEqual(player.dumps(), before)

    def test_reversed_signs_and_smoothed_four_to_one_threshold(self):
        self.assertEqual(model.comparisons(FIRST, 0), (42,))
        self.assertEqual(model.comparisons(FIRST, 8), (38,))
        with self.assertRaises(ValueError):
            model.comparisons(FIRST, 63)
        profile = model.Profile()
        for against, observed, conflict in [(2, 0, False), (3, 0, True),
                                            (6, 1, False), (7, 1, True)]:
            profile.counts[42], profile.counts[38] = against, observed
            self.assertEqual(profile.conflicts((38,)), conflict)

    def test_only_distinct_replies_vote_and_switch_is_provisional(self):
        player = model.Player([practiced()])
        player.profiles[0].costs[HISTORY[0]] = 2
        before = player.dumps()
        episode = model.Game(player)
        self.assertEqual(episode.costs(), {HISTORY[0]: 2})
        self.assertIsNone(episode.observe(FIRST, 8))
        self.assertEqual(episode.costs(), {})
        self.assertIsNone(episode.observe(FIRST, 8))
        self.assertEqual(episode.strikes, [1])
        self.assertEqual(episode.evidence, [(38,)])
        self.assertEqual(episode.observe(SECOND, 16), 1)
        self.assertEqual(episode.strikes, [2])
        self.assertEqual(episode.costs(), {})
        self.assertEqual(player.dumps(), before)

    def test_two_conflicts_in_one_reply_still_cast_one_vote(self):
        state = (18, 33, 1)
        profile = practiced()
        for _ in range(3):
            profile.learn([model.comparisons(state, 2)], [], False)
        self.assertEqual(model.comparisons(state, 8), (36, 38))
        self.assertTrue(all(profile.conflicts([i]) for i in (36, 38)))
        episode = model.Game(model.Player([profile]))
        self.assertIsNone(episode.observe(state, 8))
        self.assertEqual(episode.strikes, [1])

    def test_resume_pending_switch_and_credit_only_the_confirming_game(self):
        player = model.Player([practiced()])
        original = player.profiles[0].snapshot()
        challenge(player).finish(HISTORY, 'mate')
        self.assertEqual(player.doubts, [3])
        resumed = model.Player.loads(player.dumps())
        for p in (player, resumed):
            challenge(p).finish(HISTORY, 'mate')
            self.assertEqual(p.doubts, [6])
            challenge(p).finish(HISTORY, 'mate')
            self.assertEqual((p.active, p.doubts), (1, [0, 0]))
            self.assertEqual(p.profiles[0].snapshot(), original)
            new = p.profiles[1]
            self.assertEqual((new.games, new.counts[38]), (1, 2))
            self.assertEqual(new.costs, dict(zip(HISTORY, (2, 1, 0))))
        self.assertEqual(player.dumps(), resumed.dumps())

    def test_pending_doubts_survive_reserved_and_uninformative_games(self):
        player = model.Player([practiced()])
        challenge(player).finish(HISTORY, 'mate')
        before = player.snapshot()
        challenge(player).finish(HISTORY, 'reserved')
        model.Game(player).finish(HISTORY[-1:], 'mate')
        forced = model.Game(player)
        forced.observe((11, 33, 0), 8)  # The only exit from a1 is a2.
        forced.finish([], 'limit')
        self.assertEqual(player.snapshot(), dict(before, games=before['games']+3))

    def test_two_plausible_profiles_get_no_credit(self):
        player = model.Player([practiced(), practiced(8), practiced(8)], doubts=[0]*3)
        before = player.snapshot()['profiles']
        for _ in range(3):
            episode = challenge(player)
            self.assertIsNone(episode.choice)
            episode.finish(HISTORY, 'mate')
        self.assertEqual(player.active, 0)
        self.assertEqual(player.doubts, [model.CONFIRM, 0, 0])
        self.assertEqual(player.snapshot()['profiles'], before)

    def test_at_capacity_recall_known_or_abstain_without_eviction(self):
        for known in (False, True):
            with self.subTest(known=known):
                profiles = [practiced() for _ in range(model.CAPACITY)]
                if known:
                    profiles[-1] = practiced(8)
                player = model.Player(profiles, doubts=[0]*model.CAPACITY)
                before = player.snapshot()['profiles']
                for _ in range(3):
                    episode = challenge(player)
                    self.assertEqual(episode.choice, model.CAPACITY-1 if known else None)
                    episode.finish(HISTORY, 'mate')
                after = player.snapshot()['profiles']
                self.assertEqual(len(after), model.CAPACITY)
                self.assertEqual(after[:-1], before[:-1])
                if known:
                    self.assertEqual(player.active, model.CAPACITY-1)
                    self.assertEqual(after[-1]['games'], before[-1]['games']+1)
                else:
                    self.assertEqual(player.active, 0)
                    self.assertEqual(after, before)

    def test_reject_invalid_snapshots(self):
        valid = model.Player([practiced()]).snapshot()
        profile = valid['profiles'][0]
        for delta in [dict(format='rook-v1'), dict(profiles=[]), dict(active=True),
                      dict(active=1), dict(games=model.MAX_GAMES+1), dict(doubts=[]),
                      dict(doubts=[-1]), dict(doubts=[model.CONFIRM+1]),
                      dict(profiles=[profile]*9, doubts=[0]*9)]:
            with self.subTest(fields=delta), self.assertRaises(ValueError):
                model.Player.loads(json.dumps(dict(valid, **delta)))
        for delta in [dict(games=model.FREEZE+1), dict(counts=[0]*80),
                      dict(counts=[-1]*81), dict(counts=[3*chess.LIMIT+1]*81),
                      dict(costs=[[1, 0], [1, 1]]), dict(costs=[[64**3, 0]]),
                      dict(costs=[[1, chess.LIMIT]]), dict(costs=[[1, False]]),
                      dict(costs=[[1]])]:
            with self.subTest(fields=delta), self.assertRaises(ValueError):
                model.Player.loads(json.dumps(dict(valid, profiles=[dict(profile, **delta)])))


if __name__ == '__main__':
    unittest.main()
