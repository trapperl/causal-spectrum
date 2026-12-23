"""Compare the 010 browser lab with the published example and Python learner."""
import json
from pathlib import Path
import re
import shutil
import subprocess
import unittest

import numpy as np

import world_experiment
import world_model


HERE = Path(__file__).resolve().parent
NODE = shutil.which('node')
CHECK = """
;(() => {
  const trials = {};
  for (const n of [8, 64]) {
    for (const degree of [1, 2, 3]) {
      const x = panel.train.map(row => row.slice(0, n));
      const y = panel.y.map(row => row.slice(0, n));
      const model = fit(x, y, degree);
      const states = Array.from({length: 4}, (_, button) =>
        Array.from({length: 256}, (_, context) => predict(model, context, button)));
      trials[n + '/' + degree] = {model, states};
    }
  }
  console.log(JSON.stringify({panel, trials}));
})();
"""


class WorldLabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        batch = world_experiment.draw(1198100, 128)
        x = batch['train'][0, :, :64]
        truth = batch['truth'][0]
        cls.panel = dict(train=x, y=np.take_along_axis(truth, x, axis=1),
                         audit=batch['audit'][0], truth=truth, reserved=batch['reserved'][0])
        cls.published = json.loads((HERE/'world-results/model.json').read_text(encoding='utf-8'))

    def test_public_model_is_first_development_world(self):
        model = world_model.fit(self.panel['train'][None], self.panel['y'][None])
        self.assertEqual(json.loads(world_model.dumps(model)), self.published)

    @unittest.skipUnless(NODE, 'Node.js unavailable for the browser engine check')
    def test_embedded_panel_fits_and_all_predictions(self):
        page = (HERE/'world-lab.html').read_text(encoding='utf-8')
        scripts = re.findall(r"""<script\b[^>]*\bid=["']engine["'][^>]*>(.*?)</script\s*>""",
                             page, flags=re.I | re.S)
        self.assertEqual(len(scripts), 1, 'Expected one browser engine script')
        process = subprocess.run([NODE, '-'], input=scripts[0] + '\n' + CHECK,
                                 text=True, capture_output=True, timeout=20)
        self.assertEqual(process.returncode, 0, process.stderr)
        browser = json.loads(process.stdout)
        for field, expected in self.panel.items():
            np.testing.assert_array_equal(browser['panel'][field], expected, err_msg=field)
        grid = np.broadcast_to(np.arange(256), (1, 4, 256))
        for n in (8, 64):
            for degree in (1, 2, 3):
                with self.subTest(samples=n, degree=degree):
                    result = browser['trials'][f'{n}/{degree}']
                    model = world_model.fit(self.panel['train'][None, :, :n],
                                            self.panel['y'][None, :, :n], degree=degree)
                    self.assertEqual(result['model'], json.loads(world_model.dumps(model)))
                    if (n, degree) == (64, 2):
                        self.assertEqual(result['model'], self.published)
                    expected = world_model.predict(model, grid)[0]
                    np.testing.assert_array_equal(result['states'], expected, strict=True)


if __name__ == '__main__':
    unittest.main()
