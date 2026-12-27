"""Verify the intervention calculations and replay the stored swing on the real rig."""
import ast
import inspect
import json
from pathlib import Path
import unittest
import numpy as np

import link_spectrum as core
import link_changes
import link_changes_run
import link_spectrum_ear
import link_spectrum_run as lab
import link_transfer


class Links(unittest.TestCase):
    def test_integer_modules(self):
        for module in (core, link_changes, link_spectrum_ear, link_transfer):
            for node in ast.walk(ast.parse(inspect.getsource(module))):
                self.assertNotIsInstance(node, ast.Div)
                if isinstance(node, ast.Constant):
                    self.assertNotIsInstance(node.value, float)

    def test_swing(self):
        path = Path(__file__).resolve().parents[1]/'results/spectrum/repair-links/report.json'
        data = json.loads(path.read_text())
        u = np.array(data['swing_commands'],dtype=np.int64)
        states = lab.bench(u[None])
        self.assertEqual(int(core.terminal(states)[0]), data['search_costs'][-1])
        pulse = lab.panel(u,states[0])
        model = core.Policy(u,states[0],pulse)
        self.assertEqual(model.audit, data['response_quotient'])
        self.assertEqual(model.audit['merged'],0)
        tick = model.command(states[0,:-1],0)
        self.assertTrue(np.max(abs(tick)) <= 20)

    def test_probe(self):
        bank = link_changes_run.calibrate()
        self.assertEqual(bank.audit['active_probe']['ordered_pairs'], 15*14)
        gaps = bank.audit['margin_probe']['minimum_gaps']
        self.assertGreater(gaps[bank.robust],gaps[bank.first])
        self.assertEqual(bank.tap,bank.robust)


if __name__ == '__main__':
    unittest.main()
