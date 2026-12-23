"""Shared study runner guardrails. No downloads, scored data or held-out seeds."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import shared_run as runner


class Harness(unittest.TestCase):
    def test_smoke_fixture_and_mutations(self):
        record = runner.run('072', 'smoke', 'cpu')
        identity = dict(versions=runner.platform_info('cpu'))
        record['identity'] = identity
        decoded = json.loads(runner.encode(record))
        runner.verify(decoded, '072', 'smoke', identity)
        for path in (('seed',), ('estimated_full_seconds',), ('models', 'mirror', 'score_rows'),
                     ('models', 'single', 'model', 'parameter_bytes')):
            d = json.loads(runner.encode(record))
            entry = d
            for part in path[:-1]:
                entry = entry[part]
            entry[path[-1]] += 1
            with self.assertRaises(ValueError):
                runner.verify(d, '072', 'smoke', identity)

    def test_no_crossovers(self):
        for study in runner.TASKS:
            with self.assertRaises(ValueError):
                runner.execute(study, 'full', Path('runs/test-shared'), 'development', 'cpu')
        with self.assertRaises(ValueError):
            runner.execute('070', 'smoke', Path('runs/test-shared'), '', 'cuda')
        with self.assertRaises(ValueError):
            runner.folder_for(Path('results/test-shared'))
        runner.RUNS.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=runner.RUNS) as d:
            p = Path(d)/'trial.json'
            runner.save(p, {'ok': True})
            with self.assertRaises(FileExistsError):
                runner.save(p, {'ok': False})

    def test_disagreement(self):
        class Dummy:
            def __init__(self, label):
                self.label = label

            def scores(self, x):
                return np.full((len(x), 2), self.label, dtype=np.int64)

        models = {'cpu': Dummy(1), 'other': Dummy(2)}
        checked = runner.Checked(models, dict(predict_ns=dict.fromkeys(models, 0)))
        with self.assertRaisesRegex(ValueError, 'differ'):
            checked.scores(np.zeros((3, 2), dtype=np.uint8))

    def test_duplicate_fit(self):
        ex = runner.Experiment('cpu')
        x = np.array([[0, 0], [1, 1]])
        args = ('joint', x, x[:, 0], [(0, 1)], 2, 2)
        ex.fit(*args)
        with self.assertRaises(ValueError):
            ex.fit(*args)


if __name__ == '__main__':
    unittest.main()
