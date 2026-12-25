"""Validate stored endgame scores and replay the instant of recall."""
import json
import unittest

import opponent_check as check
import opponent_game as env
import opponent_model as model
import opponent_summary as stats
import practice_chess as chess


class OpponentCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = check.ROOT/'opponents'
        cls.data = json.loads((cls.path/'scores.json').read_text())
        cls.warm = (cls.path/'start.json').read_bytes()

    def test_boards_and_outcome_accounting(self):
        self.assertEqual(self.data['boards'], [160, 152])
        self.assertTrue(all(chess.reserved(board) for board in check.BOARDS))
        self.assertEqual(len({chess.key(*s) for s in check.BOARDS}), 312)
        self.assertEqual(len(self.data['runs']), 6*len(check.MODES))
        for r in self.data['runs']:
            index = (r['seed']-14930000)//10000
            earlier = {'A': int(self.data['old']['A']['wins'], 16)}
            self.assertEqual([(b['script'], b['attempts']) for b in r['blocks']],
                             check.schedule(index))
            for b in r['blocks']:
                self.assertEqual(sum(b['practice'].values()), b['attempts'])
                name = b['script']
                mask = int(b['wins'], 16)
                self.assertLess(mask, 1 << len(check.BOARDS))
                for k, value in check.score(mask, earlier.get(name)).items():
                    self.assertEqual(b[k], value)
                earlier.setdefault(name, mask)
        summary = stats.summarize(self.data)
        self.assertEqual(summary['automatic']['correct_switches'], 36)
        self.assertEqual(summary['automatic']['wrong_switches'], 0)
        self.assertEqual(summary['automatic']['lost_B_C'], 0)
        self.assertEqual(summary['noisy']['missed'], 4)
        self.assertEqual(summary['noisy']['wrong_switches'], 4)
        self.assertEqual(summary['noisy']['stationary_switches'], 1)

    def test_recall_at_first_commit_after_reload(self):
        # Replay the original games through the change, then stop immediately.
        # Neither the stored win masks nor the slot labels go into env.practice.
        baseline = check.probe(model.Player.loads(self.warm), 'A')
        for index, run in enumerate(r for r in self.data['runs'] if r['mode'] == 'automatic'):
            player = model.Player.loads(self.warm)
            for name, length in check.schedule(index)[:-1]:
                for _ in range(length):
                    env.practice(player, name, seed=run['seed'])
            player = model.Player.loads(player.dumps())
            self.assertNotEqual(player.active, 0)
            self.assertEqual(check.score(check.probe(player, 'A')[0], baseline[0]),
                             run['immediate'])
            for n in range(1, 33):
                env.practice(player, 'A', seed=run['seed'])
                if player.active == 0:
                    break
            self.assertEqual(player.active, 0)
            self.assertEqual(n, run['blocks'][-1]['delay'])
            self.assertEqual(check.probe(player, 'A'), baseline)
            if index == 0:
                for _ in range(32-n):
                    env.practice(player, 'A', seed=run['seed'])
                self.assertEqual(player.dumps(), (self.path/'trained.json').read_bytes())

    def test_frozen_and_pooled_controls_are_distinct(self):
        profile = model.Profile(games=model.FREEZE, costs={123: 5})
        shared = check.Pooled(profile)
        for policy in (profile, shared):
            policy.learn([], [123], True)
        self.assertEqual(profile.costs, {123: 5})
        self.assertEqual(shared.costs, {123: 0})


if __name__ == '__main__':
    unittest.main()
