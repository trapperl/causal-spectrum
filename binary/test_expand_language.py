"""085. Document isolation, shared reader, negative outcomes and saved-count checks."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import expand_corpus as corpus
import expand_language as e
import expand_sample as sample
import lag_core


class Language(unittest.TestCase):
    def test_fixed_groups(self):
        meta = corpus.manifest()
        self.assertEqual([meta[k]['targets'] for k in ['prose','code','reports']],
                         [706987,6843221,206579])
        sets = corpus.filenames('full')
        self.assertEqual(len(sets['reports']),24)
        self.assertEqual(len(e._grouping('full','transfer',sets['transfer'])),11)
        self.assertEqual([int(s.split('/')[1][:3]) for s in sets['reports']],list(range(61,85)))

    def test_source_authentication(self):
        with tempfile.TemporaryDirectory(dir='runs') as name:
            p = Path(name)/'source.md'
            raw = b'word '*130
            p.write_bytes(raw)
            h = corpus.sha1(b'blob 650\0'+raw).hexdigest()
            rec = dict(files=[p.name],targets=394,digest=e.base.digest([[p.name,650,h]]))
            with patch.object(corpus,'ROOT',p.parent):
                self.assertEqual(corpus._read(rec)[p.name],raw)
                p.write_bytes(raw[::-1])
                with self.assertRaises(ValueError):
                    corpus._read(rec)

    def test_novel_span_uses_target_and_does_not_cross_files(self):
        raw = b'Z'*225+b'a'*31+b'bc'
        span = b'a'*31+b'b'
        evaluation = {'reports':{'f':raw}}
        self.assertIn(span,corpus.novel([b'a'*31,b'b'*20],evaluation))
        got = corpus.novel([span],evaluation)
        self.assertNotIn(span,got)
        self.assertIn(b'a'*30+b'bc',got)

    def test_shared_routes_and_original_votes(self):
        rng = np.random.default_rng(888)
        docs = [rng.integers(0,9,1800,dtype=np.uint8).tobytes() for _ in range(3)]
        ex = lag_core.Experiment('cpu')
        model = e._fit(ex,'prose',docs)
        x = np.concatenate([e.mem._history(b)[0][:,:6] for b in docs])
        y = np.concatenate([e.mem._history(b)[1] for b in docs])
        earlier = e.prior.corpus._sparse(ex,'old',x,y)
        rules = tuple(rng.integers(0,2**26,4096) for _ in range(2))
        q = e.mem._history(docs[0])[0][:128]
        out,_ = e._predict(model,q,sample.select(q,rules))
        np.testing.assert_array_equal(out['six'],earlier.scores(q[:,:6]))
        for key in ('six','twelve'):
            np.testing.assert_array_equal(out[key+'_read'],sample.apply_reader(q,rules,out[key]))

    def test_freeze_and_review(self):
        rng = np.random.default_rng(554)
        docs = [rng.integers(0,12,400,dtype=np.uint8).tobytes() for _ in range(10)]
        names = {'reports':['a','b'],'transfer':['c','d']}
        ex = lag_core.Experiment('cpu')
        def open_test(stage,train):
            self.assertEqual(set(ex.records),{'reader','reader4',*corpus.LEVELS})
            self.assertTrue(all(ex.records[k]['score_rows']==0 for k in corpus.LEVELS))
            return dict(reports=dict(a=docs[6],b=docs[7]),transfer=dict(c=docs[8],d=docs[9]))
        training = dict(original=docs[:3],prose=docs[:4],mixed=docs[:6])
        with patch.object(corpus,'training',return_value=training), \
                patch.object(corpus,'evaluation',side_effect=open_test), \
                patch.object(corpus,'filenames',return_value=names), \
                patch.dict(corpus.SIZES,smoke=(3,4,6,2,2)),patch.dict(e.SAMPLES,smoke=64):
            r = e.run('smoke',23,ex)
            # Verify after JSON serialization as in the separate review process.
            data = json.loads(e.base.encode(r))
            e.verify('smoke',23,data,ex.records,ex.selections)
            self.assertIsNone(data['decision'])
            data['evaluation']['reports']['methods']['mixed_twelve']['documents'][1][0] += 1
            with self.assertRaises(ValueError):
                e.verify('smoke',23,data,ex.records,ex.selections)

    def test_separate_code_result_and_transfer_guard(self):
        good = dict(gain=.03,se=.01)
        weak = dict(gain=-.001,se=.01)
        pairs = {a+'-'+b:good for a,b in e.PAIRS}
        data = {k:dict(pairs={'all':pairs.copy(),'novel':pairs.copy()}) for k in corpus.SETS}
        data['reports']['pairs']['all']['mixed_twelve_read-prose_twelve_read'] = weak
        self.assertTrue(e._decision(data)['passed'])
        self.assertFalse(e._decision(data)['code'])
        data['transfer']['pairs']['all']['prose_twelve_read-original_six_read'] = weak
        self.assertFalse(e._decision(data)['passed'])
