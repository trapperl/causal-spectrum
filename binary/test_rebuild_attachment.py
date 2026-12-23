"""Check the local frozen-attachment rebuild path without contacting a runner."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import bridge_experiment as study
import bridge_jepa as vision
import bridge_run
import bridge_verify as replay
from rebuild_attachment import rebuild


class RebuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        vision.RUNS.mkdir(exist_ok=True)
        cls.folder = Path(cls.enterClassContext(TemporaryDirectory(dir=vision.RUNS)))
        cfg = bridge_run.settings('pilot')
        p, sizes = study.blank(), []
        for i in range(cfg['blocks']):
            opts = dict(export=cls.folder/'first.npz') if i == 0 else {}
            r, _ = study.block(cfg['base']+cfg['stride']*i, cfg['machines'], cfg['steps'], **opts)
            study.accumulate(p, r)
            sizes.append(replay.denominators(r))
            if i == 0:
                model = r['model']
        cls.model = model
        cls.summary = dict(status='complete', identity=dict(settings=cfg),
                           model_digest=study.fingerprint(model), block_denominators=sizes,
                           **study.summarize(p))

    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory(dir=self.folder)))
        self.summary = self.directory/'summary.json'
        self.summary.write_text(json.dumps(self.__class__.summary))
        self.model_file = self.directory/'model.json'
        self.model_file.write_text(json.dumps(self.model))
        self.output = self.directory/'replica.npz'

    def test_rebuild_and_existing_file(self):
        self.assertEqual(rebuild(self.summary, self.output), 0.)
        with np.load(self.folder/'first.npz', allow_pickle=False) as original, \
                np.load(self.output, allow_pickle=False) as other:
            self.assertEqual(original.files, other.files)
            for name in original.files:
                np.testing.assert_array_equal(original[name], other[name])
        with self.assertRaises(FileExistsError):
            rebuild(self.summary, self.output)

    def test_tampering_is_rejected_before_training(self):
        self.model_file.write_text('{}')
        with patch('bridge_experiment.block') as block, self.assertRaises(ValueError):
            rebuild(self.summary, self.output)
        block.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_unpublished_on_wrong_discrete_model(self):
        def fail(*args, export):
            export.write_bytes(b'partial')
            return dict(model={}), {}
        with patch('bridge_experiment.block', side_effect=fail), self.assertRaises(ValueError):
            rebuild(self.summary, self.output)
        self.assertFalse(self.output.exists())


if __name__ == '__main__':
    unittest.main()
