"""Full exchange across two Python processes without shared live objects."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

import spectrum_demo as demo

EXPECTED = Path(__file__).resolve().parents[1]/'results/spectrum/demo.json'


class Exchange(TestCase):
    def test_separate_processes_reproduce_worked_example(self):
        def run(action):
            data = subprocess.check_output([sys.executable, demo.__file__, action, packet],
                                           cwd=tmp, text=True)
            return json.loads(data)

        with TemporaryDirectory() as tmp:
            packet = Path(tmp)/'peer.csr'
            sender = run('teach')
            self.assertEqual(packet.stat().st_size, 113)
            receiver = run('receive')
        self.assertEqual(dict(seed=demo.SEED, sender=sender, receiver=receiver),
                         json.loads(EXPECTED.read_bytes()))
        self.assertTrue(sender['source_replay'] and receiver['prior_replay'])
        self.assertTrue(receiver['direct_map_replay'])
        self.assertEqual(receiver['status']['rule_id'], sender['rule_id'])
        self.assertEqual(receiver['status']['conflicts'][receiver['prior_id']], 12)
        self.assertEqual(len(receiver['target_probes']), 5)
        self.assertEqual(receiver['extra_boards_for_direct_map'], 3)
        self.assertTrue(receiver['withdrawal_requires_evidence'])
        self.assertEqual(receiver['unconfirmed_sign_errors'], 0)
        for steps, row in receiver['goals'].items():
            result = row['combined']
            self.assertEqual(len(result['commands']), int(steps))
            self.assertEqual(result['wrong_forecast_cells'], 0)
            self.assertEqual(result['predicted_distance'], result['actual_distance'])
            if int(steps) <= 24:
                self.assertTrue(result['reached'])
