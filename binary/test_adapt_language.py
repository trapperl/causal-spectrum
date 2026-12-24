"""087. Count recovery, integer normalization, frozen inference and audit."""
import json
import unittest
from unittest.mock import patch

import numpy as np

import adapt_language as a
import expand_tables
import lag_core


class Confidence(unittest.TestCase):
    def test_mass_floor_and_discarded_votes(self):
        rng = np.random.default_rng(37)
        for n in [*range(1,32),300,65535,1000000,2**24]:
            counts = rng.multinomial(n,np.full(256,1/256))
            votes = counts*a.SCALE//(n+2)
            self.assertEqual(a._support(votes[votes>0].sum()),min(n,17))
        # Most labels occur once and vanish during sparse packing.
        counts = np.array([1000000]+[1]*255)
        votes = counts*a.SCALE//(counts.sum()+2)
        self.assertEqual(np.count_nonzero(votes),1)
        self.assertEqual(a._support(votes.sum()),17)
        self.assertEqual(a._support(np.int64(0)),0)

    def test_longest_support_against_direct_counts(self):
        rng = np.random.default_rng(712)
        rows = rng.integers(0,2,(600,12),dtype=np.uint8)
        x = np.repeat(rows,np.arange(600)%24+1,axis=0)
        y = rng.integers(0,255,len(x),dtype=np.uint8)
        model = expand_tables.fit(x,y)
        q = rows[:64].copy()
        for i,v in enumerate(q):
            v[i%13:] = 255
        expected = []
        for v in q:
            count = 0
            for d in range(7,13):
                matches = int((x[:,:d]==v[:d]).all(1).sum())
                if matches:
                    count = matches
            expected.append(min(17,count))
        np.testing.assert_array_equal(a._lookup(model,q),expected)

    def test_normalized_mixture(self):
        n = np.array([0,1,2,5,17])
        short = np.tile([19,1],(5,1))
        long = np.tile([1,499],(5,1))
        fixed,adaptive = a._blend(short,long,n)
        for i,k in enumerate([0,0,1,4,16]):
            self.assertEqual(adaptive[i,0]*(8+k),adaptive[i].sum()*(8*19*25+k)//500)
            self.assertEqual(fixed[i,0]*4,fixed[i].sum()*(3*19*25+1)//500)
        self.assertEqual(adaptive.dtype,np.int64)

    def test_int64_bound_with_max_reader(self):
        # Concentrate both upper bounds on the copied target.
        def upper(depth):
            row = np.ones((1,256),np.int64)
            row[0,0] += (1+sum(1<<min(i,10) for i in range(depth)))*a.SCALE
            return a.reader.boost(np.array([0]),np.array([65536]),row)
        short,long = upper(6),upper(12)
        self.assertEqual(short.sum(),2*(64*65536+256))
        self.assertEqual(long.sum(),2*(3072*65536+256))
        fixed,adapt = a._blend(short,long,np.array([17]))
        for votes,weight in [(fixed,4),(adapt,24)]:
            expected = int(short.sum())*int(long.sum())*weight
            self.assertLess(expected,2**57)
            self.assertEqual(votes.sum(),expected)
            self.assertTrue((votes>0).all())

    def test_freeze_novelty_and_review(self):
        rng = np.random.default_rng(987)
        docs = [rng.integers(0,3,430,dtype=np.uint8).tobytes() for _ in range(10)]
        train = dict(original=docs[:3],prose=docs[:4],mixed=docs[:6])
        names = dict(reports=['a','b'],transfer=['c','d'])
        ex = lag_core.Experiment('cpu')
        def heldout(stage,all_docs):
            self.assertEqual(all_docs,train['mixed'])
            self.assertEqual(set(ex.records),{'prose','reader','reader4'})
            self.assertEqual(ex.records['prose']['train'],4*(430-256))
            self.assertEqual(ex.records['prose']['score_rows'],0)
            return dict(reports=dict(a=docs[6],b=docs[7]),transfer=dict(c=docs[8],d=docs[9]))
        with patch.object(a.corpus,'training',return_value=train), \
                patch.object(a.corpus,'evaluation',side_effect=heldout), \
                patch.object(a.corpus,'filenames',return_value=names), \
                patch.dict(a.old.SAMPLES,smoke=64):
            result = a.run('smoke',43,ex)
            r = json.loads(a.base.encode(result))
            a.verify('smoke',43,r,ex.records,[])
            self.assertIsNone(r['decision'])
            raw = docs[6]
            learner = a.old._fit(lag_core.Experiment('cpu'),'prose',train['prose'])
            rules = a.old._readers('smoke',43,lag_core.Experiment('cpu'),train['original'])
            times = dict(cpu=0,route=0)
            # Alter only the scorer's mask, including a seen sequence in file a.
            d = a._score('smoke','reports',{'a':raw,'b':docs[7]},learner,rules,
                         {raw[-32:],docs[7][-32:]},times)
            self.assertNotEqual(d['novel_sizes'],r['evaluation']['reports']['novel_sizes'])
            self.assertEqual(d['transformed_sha256'],r['evaluation']['reports']['transformed_sha256'])
            r['evaluation']['reports']['pairs']['all']['adaptive-six']['gain'] += .01
            with self.assertRaises(ValueError):
                a.verify('smoke',43,r,ex.records,[])

    def test_gates_separate_from_fixed(self):
        d = {p:dict(pairs={s:{'adaptive-'+k:dict(gain=.03,se=.01)
                            for k in ('six','twelve','fixed')} for s in ('all','novel')})
             for p in a.corpus.SETS}
        d['reports']['pairs']['all']['adaptive-fixed']['gain'] = .02
        self.assertTrue(a._decision(d)['passed'])
        self.assertFalse(a._decision(d)['beats_fixed'])
        d['transfer']['pairs']['all']['adaptive-six']['gain'] = 0.
        self.assertFalse(a._decision(d)['passed'])
        d['reports']['pairs']['all']['adaptive-twelve']['gain'] = -.03
        self.assertFalse(a._decision(d)['twelve'])

    def test_cuda_support_and_mixed_votes(self):
        try:
            import torch
        except ImportError:
            self.skipTest('Torch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        rng = np.random.default_rng(8801)
        rows = rng.integers(0,256,(40,12),dtype=np.uint8)
        x = np.repeat(rows,np.arange(len(rows))+1,axis=0)
        y = rng.integers(0,256,len(x),dtype=np.uint8)
        q = rows.copy()
        q[20:,6] ^= 1
        route = (y[:len(q)],np.arange(len(q),dtype=np.int64)*1600)
        results = []
        for device in ('cpu','cuda'):
            model = expand_tables.fit(x,y,device)
            n,votes = a._transform(model,q,model.scores(q),route)
            results.append((n,*votes))
        np.testing.assert_array_equal(results[0][0],np.minimum(np.arange(1,41),17)*(np.arange(40)<20))
        for cpu,cuda in zip(*results,strict=True):
            np.testing.assert_array_equal(cpu,cuda)
