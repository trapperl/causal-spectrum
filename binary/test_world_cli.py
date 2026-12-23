"""Run the standalone client in a fresh process, with no benchmark data."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import world_cli
import world_model


SCRIPT = Path(__file__).resolve().with_name('world_cli.py')
SAMPLES = [dict(state=9, switches=4, button=b, next_state=9 ^ (1 << b))
           for b in (3, 1, 0, 2)]


class WorldClientTests(unittest.TestCase):
    def setUp(self):
        runs = SCRIPT.parents[1] / 'runs'
        runs.mkdir(exist_ok=True)
        self.folder = Path(self.enterContext(TemporaryDirectory(dir=runs)))
        self.data = self.folder / 'observations.json'
        self.data.write_text(json.dumps(SAMPLES))

    def cli(self, *args, data='', code=0):
        result = subprocess.run([sys.executable, '-B', str(SCRIPT), *args],
                                cwd=self.folder, input=data, text=True,
                                capture_output=True, timeout=20)
        self.assertEqual(result.returncode, code, result.stderr)
        if code:
            self.assertFalse(result.stdout)
            self.assertNotIn('Traceback', result.stderr)
            return result.stderr
        self.assertFalse(result.stderr)
        return result.stdout

    def test_observations_grouped_by_button_and_repeats_preserved(self):
        extra = [dict(r, state=2, switches=15) for r in SAMPLES]
        x, y = world_cli.transitions(SAMPLES + extra)
        np.testing.assert_array_equal(x, [[[73, 242]]*4])
        np.testing.assert_array_equal(y, [[[8, 8], [11, 11], [13, 13], [1, 1]]])
        for invalid in ([], {}, SAMPLES*257, SAMPLES+[SAMPLES[0]]):
            with self.assertRaises(ValueError):
                world_cli.transitions(invalid)
        for change in (dict(next_state=16), dict(button=-1), dict(switches=True),
                       dict(state=1.0), dict(button=4), dict(hidden=0)):
            with self.assertRaises(ValueError):
                world_cli.transitions([dict(SAMPLES[0], **change), *SAMPLES[1:]])

    def test_fit_predict_vector_and_restricted_plan(self):
        summary = self.cli('fit', self.data.name, 'model.json', '--degree', '1', '--k', '1')
        self.assertEqual(json.loads(summary), dict(samples_per_button=1, degree=1, k=1))
        flags = ['model.json', '--state', '0', '--switches', '4', '--button', '1']
        self.assertEqual(json.loads(self.cli('predict', *flags)),
                         dict(next_state=2, margins=[1]*4))
        self.assertEqual(json.loads(self.cli('vector', *flags)), [0, 1, 0, 0, -1, 1, -1, -1])
        menu = [dict(switches=4, button=b) for b in (1, 0)]
        reply = json.loads(self.cli('plan', 'model.json', '--state', '0', '--goal', '3',
                                    '--controls', json.dumps(menu)))
        self.assertEqual(reply, dict(found=True, steps=[dict(menu[0], state=0, next_state=2),
                                                       dict(menu[1], state=2, next_state=3)]))

    def test_stdin_to_stdout_and_invalid_inputs(self):
        text = self.cli('fit', '-', '-', data=json.dumps(SAMPLES))
        self.assertEqual(world_model.infer(world_model.loads(text), 9, 4, 2), 13)
        self.assertIn('same number', self.cli('fit', '-', 'bad.json',
                                                data=json.dumps(SAMPLES + [SAMPLES[0]]), code=2))
        self.assertFalse((self.folder/'bad.json').exists())
        self.cli('fit', self.data.name, self.data.name, code=2)
        self.assertEqual(json.loads(self.data.read_text()), SAMPLES)

    def test_read_only_json_lines_and_recovery(self):
        self.assertEqual(json.loads(self.cli('tools')), world_model.TOOLS)
        self.cli('fit', self.data.name, 'model.json')
        path = self.folder / 'model.json'
        saved = path.read_bytes()
        req = dict(name='predict', arguments=dict(state=9, switches=4, button=3))
        plan = dict(name='plan', arguments=dict(state=9, goal=9))
        lines = [json.dumps(req), 'bad', 'x'*70000, '{"name":"fit","arguments":{}}',
                 '{"name":"predict","name":"plan","arguments":{}}', json.dumps(plan)]
        response = self.cli('tool', 'model.json', data='\n'.join(lines))
        replies = [json.loads(line) for line in response.splitlines()]
        self.assertEqual(len(replies), len(lines))
        self.assertEqual(replies[0], dict(next_state=1, margins=[4]*4))
        self.assertTrue(all('error' in r for r in replies[1:-1]))
        self.assertEqual(replies[-1], dict(found=True, steps=[]))
        self.assertEqual(path.read_bytes(), saved)


if __name__ == '__main__':
    unittest.main()
