"""085. Reader agreement, self-fed draws and privacy of sample diagnostics."""
from copy import deepcopy
import json
import unittest

import numpy as np

import expand_sample as sample
import frontier_confidence as confidence


class Generator:
    def __init__(self):
        self.calls = []

    def predict_depth(self, x, depth):
        assert x.shape == (1,12) and x.dtype == np.uint8 and x.flags.c_contiguous
        self.calls.append((x.copy(),depth))
        return np.ones((1,256),np.int64)


class Sampling(unittest.TestCase):
    def test_read4_matches_083(self):
        rng = np.random.default_rng(550)
        h = rng.integers(0,8,(41,256),dtype=np.uint8)
        scores = rng.integers(1,10**6,(41,256),dtype=np.int64)
        one, four = rng.integers(1,2**26,(2,4096),dtype=np.int64)
        expected = scores.copy()
        histories = h.copy()
        fake = dict(reader=(one,one), reader4=(four,four),
                    random=np.arange(128), writer=(np.zeros(65536,np.int64),)*2)
        answers, _ = confidence._answers(h,scores,fake)
        pred,value,bonus,mass = answers['read4']
        out = sample.apply_reader(h,(one,four),scores)
        np.testing.assert_array_equal(scores,expected)
        np.testing.assert_array_equal(h,histories)
        expected[np.arange(len(h)),value] += bonus
        np.testing.assert_array_equal(out,expected)
        np.testing.assert_array_equal(out.argmax(1),pred)
        np.testing.assert_array_equal(out.sum(1),mass)

    def test_draws_feed_next_history(self):
        rules = (np.zeros(4096,np.int64),)*2
        draws = np.array([0,2**64-1,2**63],dtype=np.uint64)
        model = Generator()
        raw,_ = sample._generate(model,6,rules,bytes(range(256)),draws)
        self.assertEqual(raw,bytes([0,255,128]))
        self.assertEqual(len(model.calls),3)
        for i,(row,depth) in enumerate(model.calls):
            self.assertEqual(depth,6)
            self.assertEqual(row.tobytes(),(bytes(range(256))+raw[:i])[-12:][::-1])

    def test_repetition_and_copying_are_distinct(self):
        raw = b'x'*64
        old = sample._measure(raw,[b'x'*17,b'x'*15])
        self.assertEqual((old['copied32'],old['repeated32'],old['longest_run']),(0,32,64))
        seen = sample._measure(raw,[b'!'+b'x'*32])
        self.assertEqual(seen['copied32'],2)
        self.assertFalse(sample._measure(b'\xff'*64,[b'a'])['valid_utf8'])

    def test_replay_and_record(self):
        self.assertTrue(all(len(p)==256 for p in sample.PROMPTS))
        model = Generator()
        rules = (np.zeros(4096,np.int64),)*2
        result = sample.run('smoke',72,model,rules,[b'example file'*9])
        sample.verify('smoke',72,result)
        self.assertNotIn('example file',json.dumps(result))
        self.assertEqual(result['methods']['6']['samples'],result['methods']['12']['samples'])
        edit = deepcopy(result)
        edit['methods']['6']['elapsed_ns'] += 20
        self.assertEqual(sample.fingerprint(edit),sample.fingerprint(result))
        edit['methods']['6']['samples'][0]['copied32'] = 3
        with self.assertRaises(ValueError):
            sample.verify('smoke',72,edit)
        with self.assertRaises(ValueError):
            sample.verify('smoke',75,result)
