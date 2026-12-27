"""Invariants and checks against the actual archived play-and-tell game."""

import json
import unittest

from chess_spectrum import Player, Referee, packed, uci
from words_spectrum import Grounding, doom_decision, doom_facts, teach
from words_spectrum_run import DATA, describe, facts, games, names, positions, select

PROMPT = "Next I want to move my knight."


class GroundedTests(unittest.TestCase):
    def test_distinct_joint_effect_splits_same_role(self):
        knight = facts((2, 0, 1, 18, 0, 0), "next")
        pawn = facts((1, 0, 12, 28, 0, 0), "next")
        model = teach([knight, pawn])
        self.assertEqual(model.decode(PROMPT), knight)
        self.assertIsNone(model.decode(PROMPT, False))
        self.assertEqual(model.table.probe(PROMPT, "Next I want to move my pawn."), "joint")
        self.assertEqual(model.decode(model.say(pawn)), pawn)
        ambiguous = Grounding([(knight, ["go"]), (pawn, ["go"])])
        self.assertIsNone(ambiguous.decode("go"))
        self.assertIsNone(model.decode("unheard"))

    def test_command_operates_before_selection_on_native_menu(self):
        with Referee() as engine:
            _, menu = engine.inspect([])
            self.assertEqual(names(menu)["Nf3"], packed("g1f3"))
            player = Player({})
            player.learn(menu, packed("e2e4"))
            model = teach(facts(describe(menu, m), kind)
                          for m in menu for kind in ("doing", "next"))
            chosen, accepted = select(player, model, menu, PROMPT)
            literal, supported = select(player, model, menu, PROMPT, False)
            self.assertTrue(accepted)
            self.assertFalse(supported)
            self.assertEqual(uci(literal), "e2e4")
            self.assertEqual(menu[chosen][1][0], 2)
            line = model.say(facts(describe(menu, chosen), "doing"))
            self.assertEqual(select(player, model, menu, line), (literal, False))

    def test_real_archive_line_and_replay(self):
        data = json.loads((DATA/"explained-moves.json").read_bytes())
        examples = {(r["game"], r["ply"]): r for r in data["examples"]}
        game = next(games((DATA/"games.pgn").read_text()))
        from collections import Counter
        counts = Counter()
        with Referee() as engine:
            list(positions(engine, game, examples, counts, data["knight_scale"]))
        self.assertEqual(counts["positions"], 2)
        self.assertEqual(counts["facts_match"], 10)
        self.assertEqual(counts["teacher_accepts"], 10)

    def test_doom_command_requires_supported_context(self):
        from binary.doom.spectrum_policy import fit
        patches = (((),), (("MOVE_LEFT",),), (("MOVE_RIGHT",),))
        model = teach(doom_facts(p, k) for p in patches for k in ("doing", "next"))
        x = (0,)*6
        player, audit = fit([(x, (1, 0, 0))]*2, [], [], patches)
        intent = "Next I will sidestep left."
        decision = doom_decision(player, audit, model, x, intent)
        self.assertFalse(decision["accepted"])
        self.assertEqual(decision["verdict"], "training_veto")
        self.assertEqual(decision["chosen"], 0)
        # The initial winner is the right strafe. Only the left strafe
        # independently passes its own validation on these matched starts.
        training = [(x, (0, 1, 1)), (x, (0, 0, 1))]
        player, audit = fit(training, [], [(x, (0, 1, 0))]*2, patches)
        decision = doom_decision(player, audit, model, x, intent)
        self.assertTrue(decision["accepted"])
        self.assertEqual((decision["base"], decision["chosen"]), (0, 1))
        self.assertEqual(decision["saying"], "I am sidestepping left.")
        unsupported = doom_decision(player, audit, model, (1,)*6, intent)
        self.assertFalse(unsupported["accepted"])
        self.assertEqual(unsupported["chosen"], 0)

    def test_doom_action_cannot_borrow_winners_calibration_or_hide_local_loss(self):
        from binary.doom.spectrum_policy import fit
        patches = (((),), (("MOVE_LEFT",),), (("MOVE_RIGHT",),))
        model = teach(doom_facts(p, k) for p in patches for k in ("doing", "next"))
        x, y = (0,)*6, (1,)*6
        intent = "Next I will sidestep right."
        training = [(x, (0, 1, 1)), (y, (0, 1, 1))]*2
        for checks, reason in (
                ([(x, (0, 1, 0))]*2, "unconfirmed"),
                ([(x, (0, 1, 1))], "unconfirmed"),
                ([(x, (1, 1, 0)), (y, (0, 1, 1)), (y, (0, 1, 1))], "local_loss"),
                ([(x, (0, 1, 1)), (x, (0, 1, 0))], "weaker_than_active")):
            player, audit = fit(training, [], checks, patches)
            result = doom_decision(player, audit, model, x, intent)
            self.assertEqual(result["verdict"], reason)
            self.assertFalse(result["accepted"])
            self.assertEqual(result["chosen"], result["base"])
        player, audit = fit(training, [], [(x, (0, 1, 1))]*2, patches)
        result = doom_decision(player, audit, model, x, intent)
        self.assertEqual((result["base"], result["chosen"]), (1, 2))
        self.assertTrue(result["accepted"])


if __name__ == "__main__":
    unittest.main()
