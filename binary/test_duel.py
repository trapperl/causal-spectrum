"""Check backpropagation, competition boundaries, scoring, and timing fallbacks."""
from unittest import TestCase
from unittest.mock import patch
import json
from pathlib import Path

import numpy as np

import duel
import duel_worker as worker
import duel_transformer as model
import spectrum_demo as demo


class Transformer(TestCase):
    def setUp(self):
        self.params = {k:v.astype('d') for k,v in model.initialize(81,16,2).items()}
        self.rng = np.random.default_rng(12)
        self.x = self.rng.normal(size=(2,10,32))
        self.valid = np.ones((2,10),bool)
        self.valid[0,7:] = False

    def test_all_parameter_derivatives(self):
        labels = np.zeros_like(self.valid)
        labels[:,2] = True
        labels[1,4] = True
        p = self.params
        loss, grads = model.objective(p,self.x,self.valid,labels)
        self.assertEqual(set(p),set(grads))
        self.assertTrue(np.isfinite(loss))
        for k,a in p.items():
            delta = self.rng.normal(size=a.shape)
            h = 1.e-6
            def value(sign):
                trial = {**p,k:a+sign*h*delta}
                return model.objective(trial,self.x,self.valid,labels)[0]
            self.assertAlmostEqual((grads[k]*delta).sum(), (value(1)-value(-1))/(2*h),
                                   delta=1.e-5, msg=k)

    def test_mask_and_order(self):
        z = model.forward(self.params,self.x,self.valid)
        order = self.rng.permutation(10)
        z2 = model.forward(self.params,self.x[:,order],self.valid[:,order])
        np.testing.assert_allclose(z[:,order],z2)
        self.x[~self.valid] += 100
        np.testing.assert_allclose(z,model.forward(self.params,self.x,self.valid))
        np.testing.assert_allclose(z[:1,:7],model.forward(self.params,self.x[:1,:7]))

    def test_exact_serialization(self):
        expected = model.initialize(211,32,2)
        with patch.object(Path,'write_text') as record:
            model.save(expected,'ignored')
        with patch.object(Path,'read_text',return_value=record.call_args.args[0]):
            result = model.load('ignored')
        for key in expected:
            np.testing.assert_array_equal(expected[key],result[key])


class Contest(TestCase):
    def test_cutoff(self):
        reply = dict(first=dict(cpu_ns=10),final=dict(cpu_ns=20))
        self.assertIsNone(duel.accept(reply,9))
        self.assertEqual(duel.accept(reply,10),'first')
        self.assertEqual(duel.accept(reply,20),'final')

    def test_measured_only_and_actual_execution(self):
        actual,start,goal,packet = duel.scenario(duel.ROOTS['pilot'])
        self.assertEqual(worker.decode(packet).shape,(18,24,24))
        weights = model.initialize(211,16,1)
        # The simulator and teacher sequence are unavailable in the decision path.
        with patch.object(demo, '_challenge',side_effect=AssertionError), \
             patch.object(demo, '_layout',side_effect=AssertionError), \
             patch.object(demo.world126,'step',side_effect=AssertionError):
            reply = worker.answer(packet,'transformer',weights)
        self.assertGreater(reply['calls'],0)
        final = duel.execute(reply['final'],actual,start,goal)
        self.assertEqual(final['wrong'],0)
        with self.assertRaises(ValueError):
            duel.execute({**reply['final'],'commands':'0'*31},actual,start,goal)
        with self.assertRaises(ValueError):
            worker.answer(packet,'transformer')

    def test_paired_counts_include_timeouts(self):
        def reply(i):
            item = dict(cpu_ns=50,wrong=0,distance=i)
            return dict(first=item,final=item,wall_ns=100,memory_bytes=100,peak_kib=100,
                        candidates=0, calls=0,work={})
        data = dict(rows=[dict(arms={arm:reply(int(arm!='spectrum')) for arm in duel.ARMS})
                          for _ in range(6)])
        report = duel.summarize(data)
        self.assertEqual(report['basic']['paired']['p'],.03125)
        self.assertEqual(duel.summarize(data,5)['spectrum']['missing'],6)
