"""Check replay validation without running the expensive full GPU profile."""
from contextlib import redirect_stdout
from io import BytesIO, StringIO
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from night_experiment import fingerprint
import trust_verify as verify


def run_block(base, n):
    return dict(base=base, scores=[(i+base//100) % n for i in range(32)]), {}


def example(large=False):
    k, n, start = (128, 256, 900000) if large else (2, 8, 899500)
    settings = dict(study='007', blocks=k, books=n, base=start, stride=100,
                    profile='overnight' if large else 'pilot')
    records = [run_block(start+100*i, n)[0] for i in range(k)]
    hashes = [fingerprint(r) for r in records]
    columns, totals = [], {}
    for method in ('original','exposed','refit','checked','weighted','selected','unique','decline'):
        for group, field in [('all','loss'),('known','correct'),('novel','wrong'),('exception','wrong')]:
            total = sum(r['scores'][len(columns)] for r in records)
            totals.setdefault(group, {})[method] = {field: total}
            columns.append('/'.join((group, method, field)))
    return dict(status='complete', completed=k, identity=dict(settings=settings),
                block_digests=hashes, digest=fingerprint(hashes),
                score_columns=columns, totals=totals,
                block_scores=[r['scores'] for r in records])


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.job = Mock(side_effect=run_block)
        fake = SimpleNamespace(block=self.job, fingerprint=fingerprint)
        self.enterContext(patch.dict(sys.modules, trust_experiment=fake))
        self.out = self.enterContext(redirect_stdout(StringIO()))

    def test_both_profiles_and_fixed_local_seeds(self):
        verify.verify(example(True), [3, 9])
        verify.verify(example(), [1])
        self.assertEqual(self.job.call_args_list,
                         [call(900300, 256), call(900900, 256), call(899600, 8)])

    def test_sample_and_replay_selection(self):
        summary = example(True)
        indices = verify.verify(summary, sample=5)
        self.assertEqual(len(set(indices)), 5)
        self.assertIn(' '.join(map(str, indices)), self.out.getvalue())
        verify.verify(summary, indices)
        self.assertEqual(self.job.call_args_list[:5], self.job.call_args_list[5:])

    def test_reject_before_cpu_work(self):
        for args in (dict(), dict(indices=[0], sample=1), dict(indices=[1,1]),
                     dict(indices=[-1]), dict(indices=[2]), dict(indices=[]),
                     dict(sample=0), dict(sample=3)):
            with self.assertRaises(ValueError):
                verify.verify(example(), **args)
        for change in (dict(status='partial'), dict(completed=1), dict(digest='a'*64),
                       dict(block_digests=['0'*64]*2), dict(block_scores=[[1],[1,2]]),
                       dict(block_scores=[[1],[True]]), dict(identity={})):
            with self.assertRaises(ValueError):
                verify.verify(dict(example(), **change), [0])
        for field in ('study','books','blocks','base','stride','profile'):
            s = example()
            s['identity']['settings'][field] = 0
            with self.assertRaises(ValueError):
                verify.verify(s, [1])
        self.job.assert_not_called()

    def test_reject_mismatched_replay_even_if_digest_list_is_consistent(self):
        s = example()
        s['block_digests'].reverse()
        s['digest'] = fingerprint(s['block_digests'])
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            verify.verify(s, [1])
        s = example()
        s['block_scores'][1][0] += 1
        s['totals']['all']['original']['loss'] += 1
        with self.assertRaisesRegex(ValueError, 'score mismatch'):
            verify.verify(s, [1])

    def test_unsampled_score_tampering_and_column_order(self):
        s = example(True)
        s['block_scores'][121][22] += 1
        with self.assertRaisesRegex(ValueError, 'novel/selected/wrong'):
            verify.verify(s, [3])
        s = example()
        s['score_columns'].reverse()
        with self.assertRaisesRegex(ValueError, 'columns'):
            verify.verify(s, [0])
        s = example()
        del s['totals']['exception']
        with self.assertRaisesRegex(ValueError, 'Missing total'):
            verify.verify(s, [0])
        self.job.assert_not_called()

    def test_invalid_input_files(self):
        for body in [b'{"completed":0,"completed":2}', b' '*2**20]:
            path = Mock()
            path.open.return_value = BytesIO(body)
            with self.assertRaises(ValueError):
                verify._read(path)


if __name__ == '__main__':
    unittest.main()
