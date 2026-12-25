"""Public station tests on the development seed and independently simulated replies."""
from dataclasses import replace
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

import spectrum
from spectrum_choice_worlds import reply
import spectrum_demo as demo
import spectrum_share as share
import spectrum_share_worlds as env


SEED = 120971


class Sharing(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.targets = list(env.targets(SEED))
        cls.mixed = cls.targets[0]
        cls.unrelated = next(t for t in cls.targets if t.kind == 'unrelated')
        cls.changed = next(t for t in cls.targets if t.kind == 'changed')

    def train(self, role, station=None, name='source'):
        station = station or share.Station()
        layout = env.source(SEED, role)
        sensor = Mock(side_effect=lambda x, b: reply(layout, b, x))
        packet = station.train(sensor, name)
        self.assertEqual(sensor.call_count, 8)
        self.assertEqual(len(packet), 113)
        np.testing.assert_array_equal(station.book.world(name).resolve().links, layout)
        return station, packet

    def pair(self):
        sender, packet = self.train('b')
        receiver, local = self.train('a')
        self.assertNotEqual(packet, local)
        receiver.offer(packet)
        return sender, receiver, packet

    def test_exchange_restart_withdraw_and_reoffer(self):
        sender, receiver, packet = self.pair()
        source = sender.dumps()
        t = self.mixed
        calls = []

        def read(x, b):
            calls.append((b, x.copy()))
            answer = t.read(x, b)
            x[:] = False  # A callback cannot mutate the station's probe.
            return answer

        reading = receiver.calibrate(0, read, t.start, t.goal, reachable=True)
        self.assertEqual([b for b, _ in calls], [0, 0, 0, 0, 1])
        self.assertEqual((reading.reason, reading.used, reading.accepted), ('unique', 5, True))
        np.testing.assert_array_equal(reading.probe, calls[-1][1])
        np.testing.assert_array_equal(reading.snapshot.links, t.links)
        self.assertEqual(int(reading.snapshot.measured.sum()), 720)
        self.assertTrue((reading.counts == 1).all())
        self.assertFalse(replace(reading, reason='impossible').accepted)
        self.assertFalse(replace(reading, counts=np.full(24, 2)).accepted)

        saved = receiver.dumps()
        receiver = share.Station.loads(saved)
        model, counts = receiver.recall(0)
        self.assertEqual(receiver.dumps(), saved)
        np.testing.assert_array_equal(counts, reading.counts)
        np.testing.assert_array_equal(model.links, t.links)
        self.assertFalse(model.measured.flags.writeable)
        self.assertFalse(model.links.flags.writeable)
        best, forecast, conditional, work = share.plan(model, t.start, t.goal)
        self.assertLessEqual(work['packed']+work['projected'], 17920)
        self.assertGreater(conditional, 0)
        np.testing.assert_array_equal(demo._replay(t.links, t.start, best.commands), forecast)
        np.testing.assert_array_equal(forecast[-1], t.goal)

        world = receiver.book.world('target-0')
        with self.assertRaises(spectrum.NeedObservation):
            world.export_rule()
        with self.assertRaises(spectrum.NeedObservation):
            world.resolve(allow_transfer=True)
        raw = receiver.book.dumps()
        receiver.withdraw()
        revised, remaining = receiver.recall(0)
        self.assertTrue((remaining == 0).any())
        self.assertFalse(np.array_equal(revised.links, t.links))
        self.assertEqual(receiver.book.dumps(), raw)
        np.testing.assert_array_equal(revised.links[model.measured], t.links[model.measured])
        receiver.offer(packet)
        self.assertEqual(receiver.dumps(), saved)
        self.assertEqual(sender.dumps(), source)
        for role, station in (('a', receiver), ('b', sender)):
            restored = share.Station.loads(station.dumps())
            self.assertTrue(demo._retained(restored.book, 'source', env.source(SEED, role),
                                           SEED, 21))

    def test_centralized_control_and_missing_specialist(self):
        solo, _ = self.train('a')
        combined = share.Station.loads(solo.dumps())
        self.train('b', combined, 'second')
        _, distributed, _ = self.pair()
        t = self.mixed
        a, both, pair = [station.calibrate(0, t.read, t.start, t.goal)
                         for station in (solo, combined, distributed)]
        self.assertFalse(a.accepted)
        self.assertTrue(both.accepted and pair.accepted)
        np.testing.assert_array_equal(both.probe, pair.probe)
        np.testing.assert_array_equal(both.snapshot.links, pair.snapshot.links)

    def test_no_sender_learns_after_a_full_target_and_only_for_later_tasks(self):
        station = share.Station()
        t = self.unrelated
        first = station.calibrate(0, t.read, t.start, t.goal, allowance=7)
        self.assertEqual((first.used, first.accepted), (7, False))
        self.assertFalse(first.counts.any())
        self.assertEqual(int(first.snapshot.measured.sum()), 7*144)
        direct = station.calibrate(1, t.read, t.start, t.goal, allowance=8)
        self.assertTrue(direct.accepted and direct.snapshot.measured.all())
        self.assertEqual(direct.used, 8)
        self.assertFalse(direct.counts.any())
        station = share.Station.loads(station.dumps())
        old, old_counts = station.recall(0)
        self.assertFalse(old_counts.any())
        np.testing.assert_array_equal(old.links, first.snapshot.links)
        # A different horizontal field, same relation with a rotated column.
        relation = np.logical_xor.reduce(t.links, axis=2)
        relation[:, 0] = np.roll(relation[:, 0], 6)
        anchor = ~t.links[..., 0]
        new = np.stack([anchor, anchor ^ relation], axis=2)
        result = station.calibrate(2, lambda x, b: reply(new, b, x), t.start, t.goal)
        self.assertEqual((result.used, result.reason, result.accepted), (5, 'unique', True))
        np.testing.assert_array_equal(result.snapshot.links, new)

    def test_changed_or_unrelated_sender_and_direct_repair(self):
        _, station, _ = self.pair()
        for t in (self.changed, self.unrelated):
            with self.subTest(kind=t.kind):
                trial = share.Station.loads(station.dumps())
                sensor = Mock(side_effect=t.read)
                result = trial.calibrate(0, sensor, t.start, t.goal, allowance=8, reachable=True)
                self.assertEqual((result.reason, sensor.call_count, result.used), ('conflict', 8, 8))
                self.assertTrue(result.accepted and result.snapshot.measured.all())
                trial.withdraw()
                model, _ = share.Station.loads(trial.dumps()).recall(0)
                np.testing.assert_array_equal(model.links, t.links)

    def test_reject_corrupt_data_and_invalid_requests_without_writes(self):
        _, station, packet = self.pair()
        raw = station.dumps()
        for invalid in (b'', raw[:-1], raw[:-1]+bytes([raw[-1] ^ 1]), station.book.dumps()):
            with self.assertRaises(ValueError):
                share.Station.loads(invalid)
        with self.assertRaises(ValueError):
            station.offer(packet[:-1]+bytes([packet[-1] ^ 1]))
        with self.assertRaises(spectrum.NeedObservation):
            station.recall(0)
        sensor = Mock(side_effect=AssertionError('Unexpected callback'))
        with self.assertRaises(ValueError):
            station.train(sensor)
        t = self.mixed
        for i, limit in ((-1, 5), (True, 5), (0, 4), (0, 9), (0, 5.0)):
            with self.assertRaises(ValueError):
                station.calibrate(i, sensor, t.start, t.goal, allowance=limit)
        sensor.assert_not_called()
        self.assertEqual(station.dumps(), raw)
