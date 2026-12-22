"""Small file-backed checks for memory isolation, recovery and decision locking."""
from pathlib import Path
import tempfile
import unittest

from .active_policy import THRESHOLD
from .memory_store import Memory


def item(key):
    return dict(id=key, a=[dict(views=1, proposed=3, strength=.1)], b=[])


def attempt(key, strength=.15):
    return dict(id=key, score=.7, observation=dict(views=1, proposed=8, strength=strength,
                                               harmonic=.2, frequency=7))


class MemoryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)/'memory.sqlite'

    def test_reopen_and_resolve(self):
        with Memory(self.path) as db:
            db.seed([item('z'), item('a')])
            self.assertEqual(db.last_round(), 0)
            self.assertEqual(db.pending(), [item('a'), item('z')])
            db.apply(1, 'b', [attempt('z'), attempt('a', THRESHOLD)])
        expected = item('z')
        expected['b'].append(attempt('z')['observation'])
        with Memory(self.path) as db:
            self.assertEqual(db.pending(), [expected])
            self.assertEqual(db.last_round(), 1)
            db.apply(2, 'a', [])
        with Memory(self.path) as db:
            self.assertEqual(db.last_round(), 2)
            db.apply(3, 'a', [attempt('z', .9)])
            self.assertEqual(db.pending(), [])
            self.assertEqual(db.log(), [
                dict(**attempt('z'), round=1, sensor='b', decision=None),
                dict(**attempt('a', THRESHOLD), round=1, sensor='b', decision=8),
                dict(**attempt('z', .9), round=3, sensor='a', decision=8)])
            with self.assertRaises(ValueError):
                db.apply(4, 'a', [attempt('z')])
            self.assertEqual(db.last_round(), 3)

    def test_failed_batch_is_atomic_and_retryable(self):
        with Memory(self.path) as db:
            db.seed([item('x'), item('y')])
            for bad in (attempt('unknown'), attempt('x'), attempt('y', float('nan')),
                        dict(attempt('y'), score=float('inf'))):
                with self.assertRaises(ValueError):
                    db.apply(1, 'b', [attempt('x', .8), bad])
        with Memory(self.path) as db:
            self.assertEqual(db.pending(), [item('x'), item('y')])
            self.assertEqual(db.log(), [])
            self.assertEqual(db.last_round(), 0)
            db.apply(1, 'a', [attempt('x')])
            self.assertEqual(len(db.pending()[0]['a']), 2)

    def test_no_seeding_twice_or_skipping_rounds(self):
        with Memory(self.path) as db:
            with self.assertRaises(ValueError):
                db.apply(1, 'b', [])
            with self.assertRaises(ValueError):
                db.seed([item('x'), item('x')])
            db.seed([])
        with Memory(self.path) as db:
            with self.assertRaises(ValueError):
                db.seed([item('z')])
            for t, s in ((0, 'a'), (2, 'b'), (1, 'c')):
                with self.assertRaises(ValueError):
                    db.apply(t, s, [])
            db.apply(1, 'a', [])
            with self.assertRaises(ValueError):
                db.apply(1, 'a', [])

    def test_never_store_outcomes_or_simulator_metadata(self):
        with Memory(self.path) as db:
            for bad in (dict(item('x'), family='hidden'),
                        dict(item('x'), b=[dict(attempt('x')['observation'], sigma=.2)]),
                        dict(item('x'), b=[attempt('x', THRESHOLD)['observation']])):
                with self.assertRaises(ValueError):
                    db.seed([item('y'), bad])
            self.assertEqual(db.pending(), [])
            db.seed([item('x')])
            with self.assertRaises(ValueError):
                db.apply(1, 'a', [dict(attempt('x'), truth=8)])
            self.assertEqual(db.log(), [])
            self.assertEqual(db.pending(), [item('x')])
