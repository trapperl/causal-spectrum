"""End-to-end rehearsal with synthetic packets and no running game."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from binary.doom import stream
from binary.doom.model import (
    EXIT, FIRE, GO, LEFT, MOVES, RIGHT, USE, WALK_FIRE, Controller, Model, Step,
    assess, caption, decode, distances, examples, slow_forecasts,
)


OPTIONS = dict(vision="grid", audio=True, slow=True)


def observation(level, volume=0):
    frame = np.full((240, 320, 3), level, dtype=np.uint8)
    pcm = np.zeros((2520, 2), dtype=np.int16)
    pcm[:, 1] = volume
    return frame, pcm


def step(view="0", action=GO, status="playing", motion=0, onset=0):
    return Step((0,) * 64, view, action, status, motion, onset)


class ModelTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.path = self.folder / "run.gz"
        self.start = observation(0)
        self.end = observation(200, 2048)

    def write(self, path, suffix, last=USE, status=EXIT):
        with stream.recording(path, {"map": "E1M1", "skill": 1}) as append:
            append(7, self.start, WALK_FIRE[::-1], "playing")
            append(11, suffix, last, status)

    def test_lossless_ordered_recording_and_crc(self):
        self.write(self.path, self.end)
        other = self.folder / "again.gz"
        self.write(other, self.end)
        self.assertEqual(stream.digest(self.path), stream.digest(other))
        self.assertEqual(stream.header(self.path)["map"], "E1M1")
        records = list(stream.packets(self.path))
        self.assertEqual([(t, a, s) for t, _, a, s in records],
                         [(7, WALK_FIRE, "playing"), (11, USE, EXIT)])
        for (_, obs, _, _), expected in zip(records, [self.start, self.end], strict=True):
            for actual, original in zip(obs, expected, strict=True):
                self.assertEqual(actual.dtype, original.dtype)
                np.testing.assert_array_equal(actual, original)
        with self.assertRaises(FileExistsError):
            self.write(self.path, self.start)
        data = bytearray(other.read_bytes())
        data[-8] ^= 1
        other.write_bytes(data)
        with self.assertRaises(OSError):
            list(stream.packets(other))

    def test_incomplete_bad_timing_extra_packets_never_publish(self):
        for game, status in (("E1M2", EXIT), ("E1M1", "invalid")):
            with self.assertRaises(ValueError):
                with stream.recording(self.path, {"map": game}) as append:
                    append(0, self.start, GO, status)
            self.assertFalse(self.path.exists())
        for first, second in (("playing", None), ("playing", 5), (EXIT, 4)):
            with self.assertRaises(ValueError):
                with stream.recording(self.path, {"map": "E1M1"}) as append:
                    append(0, self.start, GO, first)
                    if second is not None:
                        append(second, self.end, GO, EXIT)
            self.assertFalse(self.path.exists())
        with self.assertRaises(ValueError):
            with stream.recording(self.path, {"map": "E1M1"}) as append:
                append(0, (self.start[0], self.start[1][:-1]), GO, "cut")

    def test_no_future_sensor_or_current_label_leakage(self):
        self.write(self.path, self.end)
        full = decode(self.path, OPTIONS)
        cut = self.folder / "prefix.gz"
        with stream.recording(cut, {"map": "E1M1"}) as append:
            append(7, self.start, RIGHT, "cut")
        prefix = decode(cut, OPTIONS)
        self.assertEqual(full[0].row, prefix[0].row)
        self.assertEqual(full[0].view, prefix[0].view)
        self.assertNotEqual(full[0].action, prefix[0].action)
        self.assertEqual(full[1].row[52:56], (1, 0, 0, 1))
        self.assertEqual(list(examples(full)), [(full[0], 7)])
        # Forecast target is the same physical event, even when input is muted.
        muted = decode(self.path, dict(OPTIONS, audio=False))
        self.assertEqual(muted[1].row[40:52], (0,) * 12)
        self.assertEqual((muted[1].motion, muted[1].onset), (1, 1))
        self.assertEqual(list(examples(muted)), [(muted[0], 7)])

    def test_eight_step_horizon_and_right_censoring(self):
        # A new place is observed before truncation. A short negative tail is unknown.
        unseen = [step(), step("1"), step("1", status="cut")]
        self.assertEqual(list(examples(unseen)), [(unseen[0], 4)])
        flat = [step()] * 8 + [step(status="cut")]
        self.assertEqual(list(examples(flat)), [(flat[0], 0)])
        for status in ("timeout", "ambiguous", "cut"):
            short = [step(), step(status=status)]
            self.assertEqual(list(examples(short)), [])
        died = [step(), step(status="death")]
        self.assertEqual(list(examples(died)), [(died[0], 0)])
        won = [step()] * 8 + [step(status=EXIT)]
        self.assertEqual([bits for _, bits in examples(won)], [0] + [4] * 7)
        # The terminal action has no next camera frame or sound for tree fitting.
        self.assertEqual(list(examples([step(status=EXIT)])), [])
        with self.assertRaises(ValueError):
            Model.fit([[step(), step(status="cut")]], OPTIONS)

    def test_route_requires_real_exit(self):
        edges = {("a", 0): {"b": 2}, ("b", 0): {"a": 1, "c": 1},
                 ("c", 1): {EXIT: 1}, ("d", 2): {"d": 1}}
        self.assertEqual(distances(edges), {EXIT: 0, "a": 3, "b": 2, "c": 1})
        for status in ("death", "timeout", "ambiguous", "cut"):
            model = Model.fit([[step(), step("1", USE, status)]], OPTIONS)
            self.assertEqual(model.distance, {EXIT: 0})
            self.assertEqual(model.stats["exits"], 0)
            self.assertNotIn(("1", model.ids[USE]), model.edges)

    def test_delayed_forecast_distinguishes_return_from_discovery(self):
        seq = [step("a", USE)] + [step("b")] * 23 + [step("a", GO, "cut")]
        self.assertEqual(slow_forecasts([seq], {USE: 0})["a", 0], [1, 1, 0, 1])
        for end in ("cut", "timeout", "ambiguous"):
            self.assertEqual(slow_forecasts([[step(status=end)]], {GO: 0}), {})
        self.assertEqual(slow_forecasts([[step(status="exit")]], {GO: 0})["0", 0],
                         [1, 1, 1, 1])

    def test_attempts_belong_to_source_and_buttons_actually_pressed(self):
        player = Controller(None, OPTIONS, 1)
        _, source = player.observe(self.start, ())
        self.assertEqual(dict(player.attempts), {})
        _, dest = player.observe(self.end, RIGHT)
        self.assertNotEqual(source, dest)
        self.assertEqual(dict(player.attempts), {(source, RIGHT): 1})

    def test_cold_start_and_recovery_are_reproducible(self):
        def run(seed):
            player = Controller(None, OPTIONS, seed)
            actions, last = [], ()
            for _ in range(24):
                last, trace = player.choose(self.start, last)
                self.assertIn(last, MOVES)
                self.assertEqual(trace["policy"], "probe")
                actions.append(last)
            return actions
        self.assertEqual(run(71), run(71))
        self.assertNotEqual(run(71), run(72))
        model = Model.fit([[step("0" * 10), step("1" * 10, USE, EXIT)]], OPTIONS)
        player = Controller(model, OPTIONS, 8)
        player.choose(self.start, ())
        for _ in range(3):
            action, trace = player.choose(self.start, GO)
        self.assertIn(action, MOVES)
        self.assertEqual(trace["policy"], "recovery")

    def test_checkpoint_route_policy_and_commentary_replay(self):
        self.write(self.path, self.end)
        episode = decode(self.path, OPTIONS)
        model = Model.fit([episode], OPTIONS, merge=True)
        self.assertEqual(model.stats["examples"], 1)
        self.assertEqual(model.distance[episode[0].view], 2)
        out = self.folder / "model.json"
        stream.save(out, model.to_dict())
        frozen = stream.encode(model.to_dict())
        replay = Model.from_dict(stream.load(out))
        a, b = Controller(model, OPTIONS, 4), Controller(replay, OPTIONS, 4)
        prev = ()
        for obs, expected in [(self.start, WALK_FIRE), (self.end, USE)]:
            action, trace = a.choose(obs, prev)
            self.assertIn(action[0], caption(action, trace))
            self.assertEqual((action, trace), b.choose(obs, prev))
            self.assertEqual(action, expected)
            self.assertEqual(trace["top"][0]["toward_exit"], 1)
            for candidate in trace["top"]:
                self.assertTrue(all(type(x) is int for x in candidate.values()))
            prev = action
        self.assertEqual(trace["top"][0]["n"], 0)  # graph-only terminal action
        self.assertEqual(stream.encode(replay.to_dict()), frozen)
        self.assertEqual(stream.encode(model.to_dict()), frozen)
        with self.assertRaises(ValueError):
            Model.from_dict(dict(stream.load(out), format="invalid"))

    def test_unseen_actions_do_not_count_as_failed_predictions(self):
        known = [step(action=LEFT), step("1", FIRE, "death")]
        unknown = [step(action=RIGHT), step("1", USE, "death")]
        model = Model.fit([known], OPTIONS)
        report = assess(model, [known, unknown])
        self.assertEqual(report["rows"], 2)
        self.assertEqual(report["supported"], 1)
        self.assertEqual(report["correct_actions"], 1)
        self.assertEqual(report["matched_different_action"], 0)
        self.assertEqual(report["correct"], [0, 0, 0])
        self.assertEqual(Controller(model, OPTIONS, 0, "imitate").choose(self.start, ())[0], LEFT)

    def test_shuffled_actions_compared_on_matched_support(self):
        episode = [step(action=LEFT if i % 2 == 0 else RIGHT, motion=i % 2)
                   for i in range(20)] + [step(status="death")]
        model = Model.fit([episode], OPTIONS)
        report = assess(model, [episode])
        matched = report["matched_different_action"]
        self.assertGreater(matched, 0)
        self.assertEqual(report["supported"], 20)
        self.assertEqual(report["correct"][0], matched)
        self.assertEqual(report["shuffled_correct"][0], 0)


if __name__ == "__main__":
    unittest.main()
