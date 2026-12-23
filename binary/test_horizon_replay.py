"""068 and 069. Compare the portable scalar rule to the trained array program."""
from base64 import b64decode, b64encode
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import horizon_replay as replay
from rule_memory import fit


class HorizonReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(15_141_096)
        x = rng.integers(-500, 501, (256, 16), dtype=np.int32)
        delta = rng.integers(-70, 71, (256, 4), dtype=np.int32)
        cls.model = fit(x, delta, current=True, bins=32)
        cls.query = rng.integers(-100, 101, (64, 16), dtype=np.int16)
        cls.plans = rng.integers(0, 2, (128, 32), dtype=np.uint8)

    def example(self, study, n):
        steps = 8 if study == '068' else 32
        query = self.query[:n//2]
        plans = self.plans[:n, :steps]
        path = self.model.rollout(query.repeat(2, axis=0), plans)
        return dict(study=study, program=self.model.export(),
                    initial=b64encode(query.astype('<i2').tobytes()).decode(),
                    actions=np.packbits(plans, axis=1, bitorder='little').tobytes().hex(),
                    predictions=dict(compact=b64encode(path[:, :, :2].astype('<i2').tobytes()).decode()),
                    state_digest=sha256(path.astype('<i8').tobytes()).hexdigest())

    def test_all_profiles_and_discarded_history(self):
        for study, n in [('068', 16), ('068', 32), ('068', 128), ('069', 16), ('069', 32)]:
            row = self.example(study, n)
            result = replay.replay(row)
            self.assertEqual(result['trajectories'], n)
            self.assertEqual(result['angle_bytes_matched'], n*(32 if study == '068' else 128))
            self.assertEqual(result['parameter_bytes'], 1536)
            initial = np.frombuffer(b64decode(row['initial']), '<i2').reshape(-1, 16).copy()
            initial[:, :12] = 32767
            row['initial'] = b64encode(initial.tobytes()).decode()
            self.assertEqual(result, replay.replay(row))

    def test_cut_boundaries_and_repetitions(self):
        program = replay.pack_program(self.model.export())
        for cuts in self.model.thresholds.T:
            for shift in (-1, 0, 1):
                q = self.query[:1].copy()
                q[0, -4:] = cuts+shift
                ref = self.model.rollout(q, self.plans[:1, :2])[0]
                path = replay.predict(program, q[0, -4:].tolist(), self.plans[0, :2].tolist())
                np.testing.assert_array_equal(list(path), ref)
        obj = self.model.export()
        obj['thresholds'] = [[0]*31 for _ in range(4)]
        obj['tables'] = [[[k]*4 for k in range(32)] for _ in range(4)]
        obj['push'] = [[0]*4, [1]*4]
        path = replay.predict(replay.pack_program(obj), [0]*4, [0, 1])
        self.assertEqual(list(path), [(124,)*4, (249,)*4])

    def test_reject_wrong_program_and_corruption(self):
        row = self.example('069', 16)
        for change in (dict(study='067'), dict(study='068'), dict(initial=''),
                       dict(actions=row['actions'][:-2]), dict(state_digest='0'*64),
                       dict(predictions={'compact': ''})):
            with self.assertRaises(ValueError):
                replay.replay({**row, **change})
        for key, bad in [('thresholds', [3, 1]+[8]*29), ('thresholds', [3]*32),
                         ('tables', [[0]*4]*8), ('push', [-32769]*4), ('push', [1.5]*4)]:
            obj = deepcopy(row['program'])
            obj[key][0] = bad
            with self.assertRaises(ValueError):
                replay.pack_program(obj)
        program = replay.pack_program(row['program'])
        for x, plan in [([0]*16, [0]), ([0]*4, [2])]:
            with self.assertRaises(ValueError):
                list(replay.predict(program, x, plan))
        # Corrupt a rate term in the exported motor table.
        row['program']['push'][0][2] += 1
        with self.assertRaises(ValueError):
            replay.replay(row)

    def test_standard_library_cli(self):
        row = self.example('069', 16)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'model.json'
            path.write_text(json.dumps(row))
            raw = subprocess.check_output([sys.executable, '-I', '-S', replay.__file__,
                                           '--out', tmp])
            self.assertEqual(json.loads(raw), replay.replay(row))
            self.assertEqual(list(Path(tmp).iterdir()), [path])


if __name__ == '__main__':
    unittest.main()
