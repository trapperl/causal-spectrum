"""Synthetic checks for ID-free matching, tie handling and utility calibration."""
import unittest

import numpy as np

from .assoc_features import ORDERS, compare
from .active_policy import THRESHOLD
from .assoc_match import match, pick_threshold, rank, scores, search


def fixture():
    """Two sensor readings per record, with different hidden and pixel coordinates."""
    rng = np.random.default_rng(93971)
    gallery = dict(tokens=np.array(['red','blue','green','red','green','blue']))
    query = dict(count=8, strength=.82)
    for tag, dim in [('',7),('pixel_',9)]:
        basis = np.stack([np.linalg.qr(rng.normal(size=(dim,2)))[0] for _ in range(7)])
        phase = rng.uniform(-np.pi,np.pi,(7,47))
        moments = np.exp(1j*phase[:,:,None]*ORDERS).mean(axis=1)
        mean = rng.normal(size=(7,dim))
        for name,values in [('basis',basis),('moments',moments),('mean',mean)]:
            gallery[tag+name] = values[:-1]
            query[tag+name] = values[-1]
    return gallery,query


class AssocMatchTests(unittest.TestCase):
    def test_no_retrieval_by_query_metadata(self):
        gallery,q = fixture()
        initial = scores(gallery,q)
        expected = {'phase','plane','magnitude','angular','pixel','mean'}
        self.assertTrue(expected.issubset(initial))
        for token in ('red','green','unseen'):
            altered = dict(q, id=token, token=token, target=token, tokens=token,
                           truth=4, sensor='b', seed=345, kind='return', display=1)
            fresh = scores(gallery,altered)
            for method in expected:
                self.assertEqual(initial[method].shape,(len(gallery['tokens']),))
                self.assertTrue(np.all(np.isfinite(initial[method])))
                np.testing.assert_array_equal(fresh[method],initial[method])

    def test_gallery_relabeling_and_permutation(self):
        gallery,q = fixture()
        original = scores(gallery,q)
        order = np.array([5,2,0,4,1,3])
        mapping = {'red':'c','green':'a','blue':'b',None:None}
        permuted = {k:v[order] for k,v in gallery.items()}
        permuted['tokens'] = np.array([mapping[t] for t in permuted['tokens']])
        changed = scores(permuted,q)
        for method,values in original.items():
            with self.subTest(method=method):
                np.testing.assert_allclose(changed[method],values[order],atol=1.e-12)
                before,base = rank(gallery['tokens'],values)
                after,best = rank(permuted['tokens'],changed[method])
                self.assertEqual(after,mapping[before])
                self.assertAlmostEqual(best,base)

    def test_batched_alignment_matches_scalar_for_rotations_and_reflections(self):
        gallery,q = fixture()
        theta = .438
        rot = np.array([[np.cos(theta), np.sin(theta)],
                        [-np.sin(theta), np.cos(theta)]])
        for tag in ('','pixel_'):
            d = len(q[tag+'basis'])
            plane = np.eye(d)[:,:2]
            q[tag+'basis'] = plane
            # Include two coordinate conventions for the same plane and two
            # singular alignments (one shared axis and no shared axes).
            gallery[tag+'basis'][0] = plane @ rot
            gallery[tag+'basis'][1] = plane @ rot @ np.diag([-1.,1.])
            gallery[tag+'basis'][2] = np.eye(d)[:,1:3]
            gallery[tag+'basis'][3] = np.eye(d)[:,2:4]
        for j,m in enumerate(ORDERS):
            batch = scores(gallery,dict(q,count=int(m)))
            for i in range(len(gallery['tokens'])):
                with self.subTest(order=m,entry=i):
                    p, agreement = compare(gallery['basis'][i],gallery['moments'][i],
                                           q['basis'],q['moments'])
                    v, angles = compare(gallery['pixel_basis'][i],gallery['pixel_moments'][i],
                                        q['pixel_basis'],q['pixel_moments'])
                    magnitude = abs(gallery['moments'][i,j])*abs(q['moments'][j])
                    self.assertAlmostEqual(batch['plane'][i],p)
                    self.assertAlmostEqual(batch['phase'][i],p*agreement[j])
                    self.assertAlmostEqual(batch['pixel'][i],v*angles[j])
                    self.assertAlmostEqual(batch['angular'][i],magnitude)
                    self.assertAlmostEqual(batch['magnitude'][i],p*magnitude)

    def test_association_requires_both_thresholds_and_supported_order(self):
        gallery,q = fixture()
        result = search(gallery,dict(q,strength=THRESHOLD))
        token,value = result['rankings']['phase']
        self.assertIsNotNone(token)
        self.assertEqual(match(result,'phase',value),token)
        self.assertIsNone(match(result,'phase',np.nextafter(value,np.inf)))
        weak = dict(result,strength=np.nextafter(THRESHOLD,0.))
        self.assertIsNone(match(weak,'phase',value))
        for count in (1,2,17):
            self.assertIsNone(match(dict(result,count=count),'phase',value))
        ambiguous = dict(result,rankings={'phase':(None,value)})
        self.assertIsNone(match(ambiguous,'phase',value))

    def test_rank_merges_same_record_and_rejects_between_record_ties(self):
        tokens = np.array(['a','b','c','b','a','c'])
        # Both of the highest values can belong to the very same memory.
        best,value = rank(tokens,np.array([.7,.8,0.,.8,.1,.5]))
        self.assertEqual(best,'b')
        self.assertAlmostEqual(value,.8)
        best,value = rank(tokens,np.array([.7,.8,0.,.8,.1,.8]))
        self.assertIsNone(best)
        self.assertAlmostEqual(value,.8)
        # Collapsing by average would favor 'b' rather than 'a'.
        best,value = rank(tokens,np.array([-.1,.6,.2,.6,.95,.3]))
        self.assertEqual(best,'a')
        self.assertAlmostEqual(value,.95)

    def test_cutoff_maximizes_utility_without_splitting_ties(self):
        trials = [
            ([.7,.3,.1,.4,.95],[1,1,-2,-2,1]),
            ([.95,.6,.6,.5],[1,1,-2,1]),
            ([.4,.4,.4],[1,1,-2]),
            ([.3,.8,.55],[-2,-2,-2]),
            ([.1,.35,.9],[1,1,1]),
            ([.9,.9,.7,.55,.5],[1,1,-2,1,1]),
        ]
        for values,hits in trials:
            with self.subTest(values=values):
                x,y = np.asarray(values),np.asarray(hits)
                cutoff = pick_threshold(x,y)
                selected = x>=cutoff
                candidates = [x>=z for z in np.unique(x)] + [np.zeros_like(x,dtype=bool)]
                # Equal utility must keep the smaller set, including rejecting all.
                expected = max(candidates,key=lambda mask:(int(y[mask].sum()),-int(mask.sum())))
                np.testing.assert_array_equal(selected,expected)
                reversed_cutoff = pick_threshold(x[::-1],y[::-1])
                np.testing.assert_array_equal(x>=reversed_cutoff,expected)


if __name__=='__main__':
    unittest.main()
