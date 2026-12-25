"""Exercise repair through the public World and independent reset simulator."""
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

import spectrum
import spectrum_choice_worlds as env
import spectrum_demo as demo


SEED = 32640100


def short_task(kind, command=0):
    memory, actual, _, _, _ = env.setup(SEED, kind)
    start = np.zeros((24, 24), bool)
    start[3, 0] = True
    return memory, actual, start, env.reply(actual, command, start)


class Repair(TestCase):
    def test_interrupt_on_first_contradiction_then_resume_and_replay(self):
        memory, actual, start, goal, _ = env.setup(SEED, 'broken')
        world = memory.world('target')
        key = world.status()['rule_id']
        self.assertIsNotNone(key)
        calls = []

        def sensor(board, cmd):
            self.assertFalse((board & world.observations()[0][..., cmd]).any())
            calls.append((cmd, board.copy()))
            reply = env.reply(actual, cmd, board)
            board[:] = False  # Reset callbacks cannot mutate the recorded probe.
            return reply

        partial = world.repair(start, goal, 32, sensor, max_resets=1, reachable=True)
        self.assertEqual((len(calls), partial.observed, partial.conflicts), (1, 1, 1))
        self.assertEqual(world.status()['conflicts'], {key: 1})
        self.assertEqual(partial.unresolved, 288)
        self.assertFalse(partial.replaced or partial.certified)
        self.assertIsNone(partial.plan)
        self.assertIsNone(partial.forecast)
        self.assertIsNotNone(partial.pending)
        with self.assertRaises(spectrum.NeedObservation):
            world.export_rule()

        saved = memory.dumps()
        memory = spectrum.Memory.loads(saved)
        world = memory.world('target')
        with self.assertRaises(spectrum.NeedObservation):
            world.resolve(allow_transfer=True)
        pending = world.repair(start, goal, 32, reachable=True)
        self.assertIsNone(pending.plan)
        self.assertEqual((pending.observed, pending.conflicts), (0, 1))
        self.assertEqual(memory.dumps(), saved)
        repaired = world.repair(start, goal, 32, sensor, max_resets=2, reachable=True)
        self.assertEqual((len(calls), repaired.observed, repaired.conflicts), (3, 2, 6))
        for cmd, board in (partial.pending, pending.pending):
            self.assertEqual(cmd, calls[1][0])
            np.testing.assert_array_equal(board, calls[1][1])
        self.assertTrue(repaired.replaced and repaired.certified and repaired.plan.exact)
        self.assertIsNone(repaired.pending)
        self.assertEqual(repaired.unresolved, 0)
        path = demo._replay(actual, start, repaired.plan.commands)
        np.testing.assert_array_equal(path, repaired.forecast)
        np.testing.assert_array_equal(path[-1], goal)

        restored = spectrum.Memory.loads(memory.dumps()).world('target')
        self.assertEqual(restored.status()['conflicts'], {key: 6})
        self.assertIsNone(restored.status()['rule_id'])
        direct = restored.resolve()
        np.testing.assert_array_equal(direct.links, actual)
        np.testing.assert_array_equal(direct.forecast(start, repaired.plan.commands), path)
        self.assertNotEqual(spectrum.World().offer(restored.export_rule()), key)
        restored.withdraw(key)
        np.testing.assert_array_equal(restored.resolve().links, actual)

    def test_valid_packet_needs_no_reset_but_remains_conditional(self):
        memory, _, start, goal = short_task('valid', 1)
        world = memory.world('target')
        saved = memory.dumps()
        sensor = Mock(side_effect=AssertionError('Unexpected reset'))
        result = world.repair(start, goal, 1, sensor)
        self.assertTrue(result.plan.exact)
        self.assertFalse(result.certified or result.replaced)
        self.assertEqual((result.observed, result.conflicts, result.unresolved), (0, 0, 1))
        self.assertIsNone(result.pending)
        sensor.assert_not_called()
        self.assertEqual(memory.dumps(), saved)
        with self.assertRaises(spectrum.NeedObservation):
            world.export_rule()

    def test_requested_reading_is_returned_even_with_a_plausible_map(self):
        memory, _, start, goal, _ = env.setup(53182005, 'valid')
        world = memory.world('target')
        saved = memory.dumps()
        pending = world.repair(start, goal, 32, reachable=True)
        self.assertIsNotNone(pending.decision.model)
        self.assertFalse(pending.decision.incompatible)
        self.assertIsNotNone(pending.pending)
        self.assertIsNone(pending.plan)
        self.assertEqual(pending.observed, 0)
        self.assertEqual(memory.dumps(), saved)

    def test_rivals_need_one_real_reply_and_no_replacement(self):
        memory, actual, start, goal = short_task('rivals')
        world = memory.world('target')
        saved = memory.dumps()
        sensor = Mock(side_effect=lambda x, b: env.reply(actual, b, x))
        for pending in (world.repair(start, goal, 1),
                        world.repair(start, goal, 1, sensor, max_resets=0)):
            self.assertIsNone(pending.plan)
            self.assertIsNotNone(pending.pending)
            self.assertEqual(pending.observed, 0)
        sensor.assert_not_called()
        self.assertEqual(memory.dumps(), saved)
        result = world.repair(start, goal, 1, sensor)
        sensor.assert_called_once()
        self.assertEqual(result.observed, 1)
        self.assertIsNone(result.pending)
        self.assertTrue(result.plan.exact and result.certified)
        self.assertFalse(result.replaced)
        self.assertEqual(sorted(world.status()['conflicts'].values()), [0, 1])
        self.assertIsNotNone(world.status()['rule_id'])
        with self.assertRaises(spectrum.NeedObservation):
            world.export_rule()

    def test_contradictory_callback_does_not_write_even_fresh_signs(self):
        memory = spectrum.Memory()
        world = memory.world('target')
        actual = np.zeros(spectrum.SHAPE, bool)
        # One reading overlaps every horizontal stripe, forcing a repeat
        # when a fallback stripe is requested for this irregular layout.
        board = np.zeros((24, 24), bool)
        board[:, [0, 3, 6, 9, 12, 15]] = True
        world.observe(0, board, env.reply(actual, 0, board))
        saved = memory.dumps()

        def contradicted(x, b):
            self.assertEqual(b, 0)
            self.assertTrue((x & board).any() and (x & ~board).any())
            return env.reply(~actual, b, x)

        with self.assertRaisesRegex(ValueError, 'contradicts a direct observation'):
            world.repair(board, board, 1, contradicted)
        self.assertEqual(memory.dumps(), saved)

    def test_bad_limits_rejected_before_reading(self):
        memory, _, start, goal = short_task('missing')
        sensor = Mock(side_effect=AssertionError('Unexpected reset'))
        for limit in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                memory.world('target').repair(start, goal, 1, sensor, max_resets=limit)
        sensor.assert_not_called()

    def test_pool_spends_on_unresolved_maps_first_and_preserves_order(self):
        from spectrum_repair import repair_batch
        tasks, maps, seen = [], [], []
        for kind in ('rivals', 'missing', 'valid'):
            book, actual, start, goal = short_task(kind)
            tasks.append((book.world('target'), start, goal, 1))
            maps.append(actual)

        def read(i, x, b):
            seen.append(i)
            return env.reply(maps[i], b, x)

        with self.assertRaises(ValueError):
            repair_batch(tasks+tasks[:1], read)
        with self.assertRaises(ValueError):
            repair_batch(tasks, read, budget=-1)
        results = repair_batch(tasks, read, budget=1)
        self.assertEqual(seen, [1])
        self.assertEqual([row.observed for row in results], [0, 1, 0])
        self.assertIsNone(results[0].plan)
        self.assertTrue(results[1].plan.exact and results[2].plan.exact)
        again = repair_batch(tasks, read)
        self.assertEqual(seen, [1, 0])
        self.assertTrue(all(r.plan.exact for r in again))
