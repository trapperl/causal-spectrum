import json
from unittest import TestCase
from xml.etree import ElementTree

import plot123
import precision123


class Diagnostics(TestCase):
    def test_fraction_reference_and_roundtrip(self):
        folder = plot123.FOLDER
        model = json.loads((folder/'model.json').read_bytes())
        rows = json.loads((folder/'pairs.json').read_bytes())
        result = precision123.audit(rows, model)
        self.assertEqual(result, json.loads((folder/'precision.json').read_bytes()))
        self.assertEqual(result['threshold_changes'], 0)
        self.assertEqual(result['first_switch_changes'], [])
        self.assertLess(result['max_absolute_score_bound'], 2**31)
        model['cutoffs']['24'][0] += 1
        with self.assertRaises(ValueError):
            precision123.audit(rows, model)

    def test_chart_uses_only_long_goals(self):
        pilot = json.loads((plot123.FOLDER/'pilot.json').read_bytes())
        svg = ElementTree.fromstring(plot123.render(pilot))
        self.assertIn('123 stopping rule added 0', svg.find('{*}desc').text)
        self.assertIn('122 ranker added 2', svg.find('{*}desc').text)
        pilot['result']['stats']['24']['log']['goals'] += 1
        with self.assertRaises(ValueError):
            plot123.render(pilot)
