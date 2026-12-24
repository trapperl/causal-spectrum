from unittest import TestCase

import certify118 as check


class LocalRule(TestCase):
    def test_frozen_graph_and_router(self):
        report = check.audit(check.design.frozen())
        self.assertEqual(report['total'], 144)
        self.assertEqual(sum(report['input_counts'].values()), report['total'])
        self.assertEqual(report['bytes'], 74)

    def test_wrong_graph_rejected(self):
        _, nodes = check.design.frozen()
        with self.assertRaises(ValueError):
            check.audit((1, nodes))

