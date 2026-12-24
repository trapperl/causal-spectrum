"""085. Independently count exact byte strings and check sparse extension edges."""
import unittest

import numpy as np

import expand_tables as extended
import scale_sparse as six


def mixed():
    rng = np.random.default_rng(15078501)
    x = rng.integers(3, size=(600,12), dtype=np.uint8)
    x[:256,:] = 0
    x[256:260,:] = 255
    y = rng.integers(256, size=len(x), dtype=np.uint8)
    y[:256] = np.arange(256,dtype=np.uint8)
    y[256] = 255
    q = np.vstack((x[::23],x[256:257],x[-5:,::-1],255-x[-3:]))[::-1]
    return x,y,q


def rare():
    # The first label rounds away at depth six, but is the unique target for
    # its seventh-byte extension. Another parent follows this compacted run.
    x = np.zeros((65538,12),np.uint8)
    x[0,6] = 77
    x[-1,5:] = 255
    y = np.full(len(x),30,np.uint8)
    y[0],y[-1] = 0,19
    return x,y,x[[0,1,-1]]


def brute(x,y,q):
    """Reference by equality masks. No packed addresses or table lookups."""
    out = []
    for query in q:
        votes = 1+65536*np.bincount(y,minlength=256)//len(y)
        hits = np.ones(len(y),bool)
        for j,byte in enumerate(query):
            hits &= x[:,j] == byte
            unit = 65536*np.bincount(y[hits],minlength=256)//(hits.sum()+2)
            votes += unit << min(j,10)
            if j==5:
                first = votes.copy()
        out.append(np.concatenate((first,votes)))
    return np.array(out)


class Extended(unittest.TestCase):
    def test_both_depths_and_layout(self):
        x,y,q = mixed()
        m = extended.fit(x,y)
        ref = six.fit(x[:,:6],y)
        votes = m.scores(q)
        np.testing.assert_array_equal(votes,brute(x,y,q))
        np.testing.assert_array_equal(votes[:,:256],ref.scores(q[:,:6]))
        np.testing.assert_array_equal(votes[:,:256],m.predict_depth(q,6))
        np.testing.assert_array_equal(votes[:,256:],m.predict_depth(q,12))
        meta = m.describe()
        self.assertEqual(meta,extended.fit(x[::-1],y[::-1]).describe())
        for a,b in [('six_sha256','sha256'),('six_bytes','parameter_bytes'),
                    ('six_entries','entries'),('six_rows','rows')]:
            self.assertEqual(meta[a],ref.describe()[b])
        self.assertEqual(meta['parameter_bytes'],2160+10*meta['entries'])
        self.assertEqual(meta['classes'],512)
        self.assertEqual(meta['classes_per_depth'],256)

    def test_rare_rounded_vote_survives_extension(self):
        x,y,q = rare()
        votes = extended.fit(x,y).scores(q)
        np.testing.assert_array_equal(votes,brute(x,y,q))
        self.assertEqual(votes[0,0],1)
        self.assertGreater(votes[0,256],1)
        self.assertEqual(votes[1,256],1)
        self.assertGreater(votes[2,256+19],votes[2,19])

    def test_absent_child_never_aliases_another_context(self):
        x = np.full((2,12),45,np.uint8)
        x[:,7] = [0,2]
        y = np.array([1,2],np.uint8)
        q = np.repeat(x[:1],3,axis=0)
        # Miss at the eighth byte in the gap between two sorted entries.
        # Without an explicit miss, the next byte could match the other path.
        q[0,7] = 1
        q[1,6] = 44
        q[2,5] = 44
        scores = extended.fit(x,y).scores(q)
        np.testing.assert_array_equal(scores,brute(x,y,q))
        np.testing.assert_array_equal(scores[1:,:256],scores[1:,256:])
        self.assertEqual(scores[0,257],scores[0,258])

    def test_final_weight_cap_and_batch_boundary(self):
        x = np.full((1,12),255,np.uint8)
        y = np.array([255],np.uint8)
        q = np.zeros((extended.BATCH+1,12),np.uint8)
        q[-2:] = 255
        q[-2,-1] = 0
        votes = extended.fit(x,y).scores(q)
        self.assertEqual(votes.dtype,np.int64)
        self.assertTrue((votes[:-2,511]==65537).all())
        self.assertEqual(votes[-1,511]-votes[-2,511],1024*(65536//3))
        self.assertEqual(votes[-1,255],65537+63*(65536//3))

    def test_input_constraints(self):
        x,y,q = mixed()
        for a,b in ((x[:,:6],y),(x.astype(float),y),(x,y[:-1]),(x,y.astype(int)),
                    (x[:0],y[:0])):
            with self.assertRaises(ValueError):
                extended.fit(a,b)
        with self.assertRaises(ValueError):
            extended.fit(x,y,'unknown')
        m = extended.fit(x,y)
        with self.assertRaises(ValueError):
            m.scores(q[:,:6])
        with self.assertRaises(ValueError):
            m.predict_depth(q,10)

    def test_cuda(self):
        try:
            import torch
        except ImportError:
            self.skipTest('Torch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        for x,y,q in (mixed(),rare()):
            cpu = extended.fit(x,y)
            gpu = extended.fit(x[::-1],y[::-1],'cuda')
            self.assertEqual(cpu.describe(),gpu.describe())
            for test in (q,np.full((3,12),189,np.uint8)):
                np.testing.assert_array_equal(gpu.scores(test),brute(x,y,test))
                for n in (6,12):
                    np.testing.assert_array_equal(gpu.predict_depth(test,n),
                                                  cpu.predict_depth(test,n))
