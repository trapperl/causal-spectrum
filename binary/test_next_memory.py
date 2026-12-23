"""079. Check causal features, matched controls and recovery of saved scores."""
import unittest
from unittest.mock import patch

import numpy as np

import lag_core
import next_memory as mem


class Memory(unittest.TestCase):
    def test_history_ends_before_target(self):
        raw = bytes(range(256))+b'ab'
        x, y = mem._history(raw)
        self.assertEqual(x.shape, (2,256))
        self.assertEqual(bytes(x[0]), raw[255::-1])
        self.assertEqual(bytes(x[1]), raw[256:0:-1])
        self.assertEqual(bytes(y), b'ab')
        self.assertEqual(bytes(mem._history(raw[:256]+b'zz')[0][0]), bytes(x[0]))

    def test_training_label_counts_only_next_window(self):
        for gap in (3, 256, 257):
            raw = b'a'*254+b'xyz'+b'_'*(gap-3)+b'xyz'+b'abc'*30
            expected = [int(raw[i-2:i+1] in raw[i-1:i+257]) for i in range(256, len(raw))]
            np.testing.assert_array_equal(mem._repeat(raw), expected)
            self.assertEqual(expected[0], int(gap<=256))

    def test_comparison_bits_stop_at_oldest_byte(self):
        x = np.random.default_rng(42).integers(0,3,(2,256),dtype=np.uint8)
        rows = mem._expand(mem._patterns(x)).reshape(2,256,12)
        for raw, table in zip(x,rows):
            for i, bits in enumerate(table):
                self.assertEqual(list(bits), [i+j+1<256 and raw[j]==raw[i+j+1]
                                              for j in range(12)])

    def test_recall_is_address_retrieval_only(self):
        x, answers, lags = mem._challenge(132,64)
        np.testing.assert_array_equal(x[::2,:6], x[1::2,:6])
        np.testing.assert_array_equal(x[::2,12:], x[1::2,12:])
        self.assertTrue(np.all(answers[:,0]!=answers[:,1]))
        self.assertTrue(np.all(lags[:,0]>128) and np.all(lags[:,1]<=128))
        # The ideal pattern has a positive rank, yet zero weight after thresholding.
        reader = np.zeros(4096,np.int64)
        reader[-1] = 1
        writer = np.zeros(65536,np.int64)
        data = mem._probe(132,64,reader,writer,np.arange(128))
        for name in ('read','suffix'):
            self.assertEqual(data[name]['both'],64)
        for name in ('wrong','recent','keep','random'):
            self.assertEqual(data[name]['both'],0)
        routes = mem._routes(x,reader,writer,np.arange(128))
        self.assertFalse(routes['read'][1].any())

    def test_controls_and_weighted_winner(self):
        rng = np.random.default_rng(11)
        x = rng.integers(0,8,(60,256),dtype=np.uint8)
        routes = mem._routes(x,rng.integers(1,2**26,4096),rng.integers(0,17,65536),
                             np.arange(0,256,2))
        np.testing.assert_array_equal(routes['wrong'][2], (routes['read'][2]+128)%256)
        for key in ('wrong','suffix'):
            np.testing.assert_array_equal(routes[key][1], routes['read'][1])
        self.assertTrue(np.all(routes['recent'][2]<128))
        self.assertTrue(np.all(routes['random'][2]%2==0))
        scores = rng.integers(1,5,(len(x),256))
        for k,(pred,value,bonus,total) in mem._forecast(scores,routes).items():
            exact = scores.copy()
            if k!='base':
                exact[np.arange(len(x)),routes[k][0]] += scores.sum(1)*routes[k][1]//65536
            np.testing.assert_array_equal(pred,exact.argmax(1))
            np.testing.assert_array_equal(total,exact.sum(1))

    def test_frozen_fit_and_corrupt_record(self):
        ex = lag_core.Experiment('cpu')
        rng = np.random.default_rng(17)
        train, test = ['a','b','c'], ['d','e']
        data = {k:rng.integers(0,8,1152,dtype=np.uint8).tobytes() for k in train+test}
        def read(_, names):
            if names==test:
                self.assertEqual(set(ex.records),{'base','writer','reader'})
                self.assertEqual(ex.records['reader']['score_rows'],4096)
                self.assertEqual(ex.records['writer']['score_rows'],65536)
            return {k:data[k] for k in names}
        with patch.object(mem.corpus,'_plan',return_value=({}, {}, [(train,test)])), \
                patch.object(mem.text,'_read',side_effect=read):
            result = mem.run('smoke',356,ex)
            mem.verify('smoke',356,result,ex.records,[])
            result['pairs']['read-base']['gain'] += 0.1
            with self.assertRaises(ValueError):
                mem.verify('smoke',356,result,ex.records,[])
