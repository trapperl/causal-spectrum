"""Independent behavioral checks on the hidden discovery simulators."""
from itertools import product
import json
import unittest

from discovery_box import FAMILIES, _settings, box


def read(machine, word, state=0):
    for action in word:
        state = machine['next'][state][action]
    return machine['out'][state]


def reference(family, roles, variant, word):
    a, b, c = roles
    if family == 'case_a':
        # The last explicit write discards all prior parity.
        start = max((i+1 for i, x in enumerate(word) if x == b), default=0)
        return (variant if start else 0) ^ (word[start:].count(a) % 2)
    if family == 'case_b':
        count = 0
        for x in word:
            if x == a and count < 2+variant:
                count += 1
            elif x == b and count > 0:
                count -= 1
        return int(count == 2+variant)
    if family == 'case_c':
        events = [x for x in word if not (variant and x == c)]
        return sum(pair == (a, b) for pair in zip(events, events[1:])) % 2
    queue = [0, 0, 0]
    for x in word:
        if x == c and variant:
            queue.append(queue.pop(0))
        elif x != c:
            queue.pop(0)
            queue.append(int(x == b))
    return queue[0]


class DiscoveryBoxTests(unittest.TestCase):
    def test_all_short_words(self):
        for family in FAMILIES:
            checked = set()
            for i in range(32):
                roles, variant = _settings(family, 33, i)
                if variant in checked:
                    continue
                checked.add(variant)
                m = box(family, 33, i)
                for length in range(7):
                    for word in product(range(3), repeat=length):
                        self.assertEqual(read(m, word), reference(family, roles, variant, word))
            self.assertEqual(checked, {0, 1})

    def test_reachable_and_distinguishable(self):
        for family in FAMILIES:
            for index in range(12):
                m = box(family, 11, index)
                n = len(m['next'])
                self.assertEqual(m['out'][0], 0)
                self.assertEqual(set(m['out']), {0, 1})
                reached = {0}
                for _ in range(n):
                    reached.update({dest for i in reached for dest in m['next'][i]})
                self.assertEqual(reached, set(range(n)))
                # Refine the partition by output and the classes of all successors.
                labels = m['out']
                for _ in range(n):
                    table = {}
                    revised = []
                    for i, row in enumerate(m['next']):
                        sig = (labels[i], *(labels[j] for j in row))
                        revised.append(table.setdefault(sig, len(table)))
                    labels = revised
                self.assertEqual(len(set(labels)), n)

    def test_replay_and_variation(self):
        for family in FAMILIES:
            outputs = set()
            for seed in (11, 22, 33, 44, 55):
                for i in range(10):
                    m = box(family, seed, i)
                    outputs.add(json.dumps(m['next']))
                    self.assertEqual(m, json.loads(json.dumps(m)))
                    m['next'][0][0] = -1
                    self.assertGreaterEqual(box(family, seed, i)['next'][0][0], 0)
            self.assertGreaterEqual(len(outputs), 6)

    def test_bad_arguments(self):
        for args in [('unavailable', 11, 0), ('case_a', -1, 1),
                     ('case_b', 1, True), ('case_c', 1.0, 10)]:
            with self.assertRaises(ValueError):
                box(*args)


if __name__ == '__main__':
    unittest.main()
