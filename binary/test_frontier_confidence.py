"""083. Confidence, causal lookup, scale, record integrity and independent controls."""
from decimal import Decimal, localcontext
from unittest.mock import patch
import unittest

import numpy as np

import frontier_confidence as c
import lag_core


class Confidence(unittest.TestCase):
    def test_integer_lower_score(self):
        with localcontext() as context:
            context.prec = 70
            for n in [1,2,3,14,17,326,4001,2**24]:
                for h in sorted({0,n//3,n//2,n-1,n}):
                    # Independent Wilson expression using proportions and high precision.
                    p = Decimal(h)/n
                    low = (n*p+2-2*(n*p*(1-p)+1).sqrt())/(n+4)
                    self.assertEqual(c.lower(h,n),int(low*65536))
        self.assertEqual(c.lower(0,0),0)
        with self.assertRaises(ValueError):
            c.lower(2,1)

    def test_observed_reversal(self):
        self.assertGreater(13*65536//16,266*65536//328)
        self.assertLess(c.lower(13,14),c.lower(266,326))
        self.assertEqual(c.lower(13,14),44500)
        self.assertEqual(c.lower(266,326),50415)

    def test_nested_sample(self):
        idx = c._ids(1000,54,12,123)
        self.assertEqual(len(set(idx)),216)
        ref = np.random.default_rng([12,79001]).choice(1000,54,replace=False)
        np.testing.assert_array_equal(ref,idx[:54])
        self.assertFalse(np.array_equal(idx,c._ids(1000,54,12,124)))

    def test_untouched_suffix_and_identical_boost(self):
        legacy = np.zeros(4096,np.int64)
        legacy[2111],legacy[4095] = 54000000,52000000
        adjusted = np.zeros_like(legacy)
        adjusted[2111],adjusted[4095] = 44500,50415
        rules = dict(reader=(legacy,adjusted),reader4=(legacy,adjusted),
                     writer=(np.zeros(65536,np.int64),)*2,random=np.arange(128))
        # This is the rare partial match from 079. New ranks should reverse it.
        q = np.full((1,256),ord('x'),np.uint8)
        for i,key in [(0,b'ABCDEF code:'),(24,b'AYYYYY code:'),(130,b'ABCDEF code:')]:
            q[0,i:i+12] = list(key[::-1])
        q[0,23],q[0,129] = 1,2
        scores = np.ones((1,256),np.int64)
        pred,pos = c._answers(q,scores,rules)
        self.assertEqual(pos['read'][0],23)
        for k in ('wilson','exact','suffix','wilson4'):
            self.assertEqual(pos[k][0],129)
            self.assertEqual(pred[k][2][0],pred['read'][2][0])
            self.assertEqual(pred[k][0][0],2)
        self.assertEqual(pred['read'][0][0],1)
        self.assertEqual(pos['recent'][0],23)
        self.assertLess(pos['random'][0],128)

    def test_hard_control_and_bias_free_ties(self):
        scores = np.zeros(4096,np.int64)
        rules = dict(reader=(scores,scores),reader4=(scores,scores))
        data = c._probe_stats(c._probe(19,64,rules),64)
        self.assertEqual(data['both']['suffix'],64)
        self.assertEqual(data['both']['exact'],64)
        self.assertEqual(data['both']['read'],0)
        masked = c._probe(19,64,rules,True)
        self.assertEqual(masked['exact'],masked['read'])

    def test_report_protocol_pairing(self):
        groups = c._groups(list(c.FRESH),True)
        self.assertEqual(len(groups),11)
        self.assertTrue(all(len(g)==2 for g in groups))
        self.assertEqual(sum(n-256 for n,_ in c.FRESH.values()),149109)

    def test_frozen_fit_and_saved_metrics(self):
        ex = lag_core.Experiment('cpu')
        rng = np.random.default_rng(29)
        plan = [(['a','b'],['c','d']),(['e','f'],['g','h'])]
        docs = {k:rng.integers(0,9,520,dtype=np.uint8).tobytes() for k in 'abcdefgh'}
        def read(_,names):
            if names[0] in 'cg':
                self.assertEqual(set(ex.records),{'reader','reader4','writer','base'})
                for name in ('reader','reader4','writer'):
                    self.assertGreater(ex.records[name]['score_rows'],0)
            return {k:docs[k] for k in names}
        with patch.dict(c.SIZES,smoke=(128,32)), \
                patch.object(c.corpus,'_plan',return_value=({}, {}, plan)), \
                patch.object(c.old.text,'_read',side_effect=read):
            r = c.run('smoke',81,ex)
            c.verify('smoke',81,r,ex.records,ex.selections)
            r['text']['new']['paired']['wilson-read']['gain'] += .01
            with self.assertRaises(ValueError):
                c.verify('smoke',81,r,ex.records,ex.selections)

    def test_main_and_secondary_results_are_separate(self):
        good = dict(gain=.1,se=.01)
        lack = dict(gain=0.,se=.01)
        pairs = {a+'-'+b:lack for a,b in c.PAIRS}
        pairs.update({'wilson-read':good,'wilson-base':good})
        text = {'new':dict(paired=pairs)}
        clean = dict(stats=dict(both={'wilson':100},paired=pairs))
        result = c._decision(text,{'clean':clean,'masked':clean},100)
        self.assertTrue(result['passed'])
        self.assertFalse(result['retention'] or result['beats_suffix'] or result['scale'])
        pairs['wilson-read'] = lack
        self.assertFalse(c._decision(text,{'clean':clean,'masked':clean},100)['passed'])
