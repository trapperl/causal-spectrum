"""End-to-end I/O and deterministic replay on artificial integer fixtures."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from binary.ink_bank import ANIMALS
from binary.ink_draft import Drafter
from binary.ink_train import _used_signals, run
from binary.test_ink_roles import fixture


def _bank(folder, second):
    # The first bit repeats a three-pixel role. Independent source IDs
    # elsewhere on the page make every training and held-out page unique.
    for i, animal in enumerate(ANIMALS):
        n = 1464
        pixels = np.zeros((n, 784), dtype=np.uint8)
        rows = np.random.default_rng(i).permutation(n)
        source = np.arange(n, dtype=np.uint32) + i * n
        for b in range(16):
            pixels[:, 160 + b] = 100 * ((source >> b) & 1)
        pattern = np.array([0, 1, 2, 4, 5, 6], dtype=np.uint32)[np.arange(n) % 6]
        # The first four development queries encounter an unseen (1, 1)
        # pair in the second piece, without any unknown training row.
        pattern[1000:1004] = 3
        for b, pixel in enumerate(second):
            pixels[rows, pixel] = 255 * ((pattern >> b) & 1)
            pixels[:, 0] ^= pixels[:, pixel]
        np.save(folder.joinpath(animal + '.npy'), pixels)


def _reject(value):
    raise AssertionError('noninteger numeric literal in run files: ' + value)


def _load(path):
    return json.loads(path.read_text(encoding='utf-8'),
                      parse_float=_reject, parse_constant=_reject)


class DrawingIntegration(unittest.TestCase):
    def test_ten_class_smoke_and_checkpoint_replay(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            pieces, roles = fixture()
            left, right, _ = pieces[1]
            join = next(r for r in roles['joins']
                        if (r['left'], r['right']) == (-1-left, -1-right))
            join['count'][0] += join['count'][3]
            join['count'][3] = 0
            piece_file = folder.joinpath('pieces.json')
            roles_file = folder.joinpath('roles.json')
            piece_file.write_text(json.dumps(dict(
                format='causal-spectrum-pieces-v1', source='claude-unforced',
                training_only=True, integer_only=True, pieces=pieces)), encoding='utf-8')
            roles_file.write_text(json.dumps(roles), encoding='utf-8')
            _bank(folder, pieces[1])
            out = folder.joinpath('smoke')
            args = folder, piece_file, roles_file, out, 'a' * 40
            with redirect_stdout(StringIO()):
                run(*args, smoke=True)
            with self.assertRaises(FileExistsError):
                run(*args, smoke=True)

            report = _load(out.joinpath('summary.json'))
            self.assertEqual(report['source']['animals'], list(ANIMALS))
            self.assertEqual(set(report['results']), set(ANIMALS))
            self.assertTrue(report['source']['smoke'])
            self.assertEqual(report['source']['revision'], 'a' * 40)
            self.assertEqual(_load(out.joinpath('source.json')), report['source'])
            self.assertTrue(out.joinpath('drafts.svg').stat().st_size)
            raw = report['decision']['aggregate']
            for arm in ('frozen', 'repaired', 'no_roles', 'scrambled', 'mode'):
                self.assertEqual(raw[arm]['hidden'], 10 * 8 * 784)
                self.assertEqual(raw[arm]['pages'], 10 * 8 * 79)
            self.assertGreater(raw['repaired']['used_roles'], 0)
            self.assertGreaterEqual(raw['repaired']['unknown_role_abstentions'], 40)
            self.assertEqual(raw['no_roles']['used_roles'], 0)
            self.assertEqual(raw['no_roles']['unknown_role_abstentions'], 0)
            for animal, result in report['results'].items():
                with self.subTest(animal=animal):
                    root = out.joinpath(animal)
                    self.assertEqual(result['train_sources'], 64)
                    self.assertEqual(result['dev_sources'], 8)
                    self.assertEqual(_load(root.joinpath('report.json')), result)
                    checkpoint = _load(root.joinpath('memory.json'))
                    self.assertEqual(len(checkpoint['records']), 79)
                    flags = {f: (j, codes) for f, j, codes in checkpoint['signals']}
                    self.assertTrue(flags)
                    records = checkpoint['records']
                    relation = Drafter(records, signals=_used_signals(records, flags))
                    train = _load(root.joinpath('evidence.json'))
                    self.assertEqual(len(set(train)), 64)
                    self.assertTrue(all(relation.valid(page) for page in train))
                    replay, stats = relation.draw(result['first_draft_seed'])
                    self.assertIsNotNone(replay)
                    self.assertTrue(relation.valid(replay))
                    self.assertEqual(_load(root.joinpath('repaired-drafts.json')), [replay])
                    for name, value in stats.items():
                        self.assertEqual(result['draws']['repaired'][name], value)
                    self.assertEqual(len(_load(root.joinpath('witnesses.json'))), 79)
                    for arm in ('frozen', 'repaired', 'no_roles'):
                        self.assertEqual(result['draws'][arm]['attempts'], 1)
                        self.assertEqual(len(_load(root.joinpath(arm+'-drafts.json'))), 1)
