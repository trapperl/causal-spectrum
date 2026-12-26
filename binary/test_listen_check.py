"""Audit the frozen comparison, saved checkpoints and paired replays."""
from hashlib import sha256
import json
from unittest import TestCase

import numpy as np

import av_check
from listen_build import validate
import listen_check as study


class Evidence(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report, cls.lab, cls.model = [json.loads((study.OUT/p).read_bytes())
                                          for p in ('scores.json', 'replay.json', 'model.json')]
        cls.rigs = study.layouts(study.SEED, study.SETTINGS)
        cls.n = study.SETTINGS*study.PER

    def test_paired_unit_and_control_exclusion(self):
        # Changing every copy outcome cannot affect the main comparison.
        a = np.zeros((3, 10, study.PER), int)
        b = np.zeros_like(a)
        b[2] = 1
        b[:2, 0] = 2
        result = study.paired({'reason': a}, {'reason': b})
        self.assertEqual(result, dict(wins=1, losses=0, ties=9, p=1.))
        b[0, 1:6, 0] = 1
        self.assertEqual(study.paired({'reason': a}, {'reason': b})['p'], .03125)

    def test_source_and_geometry(self):
        data, pcm = study.changed(study.SEED, self.rigs)
        real, fake, copy = np.split(pcm, 3)
        self.assertEqual(real.shape, (self.n, 2, 160))
        np.testing.assert_array_equal(real, copy)
        self.assertTrue((real != fake).any(axis=(1, 2)).all())
        _, site, side, _, start, hit, *_ = data
        self.assertTrue(((hit >= start) & (hit < start+5)).all())
        for i, rig in enumerate(self.rigs):
            self.assertEqual(rig.mass < .45, i % 4 < 2)
            self.assertEqual(rig.mics[0] < rig.mics[1], i % 2 == 1)
            ids = slice(i*study.PER, (i+1)*study.PER)
            np.testing.assert_array_equal(np.bincount(2*site[ids]+(side[ids] > 0)), [2]*4)

    def test_frozen_models_and_reload(self):
        self.assertEqual(self.report['sha256'], sha256((study.OUT/'model.json').read_bytes()).hexdigest())
        for source, digest in self.model['base'].items():
            self.assertEqual(digest, sha256((study.BASE/source/'model.json').read_bytes()).hexdigest())
        model, load = study.load()
        slots = study.train(model, load, self.rigs, study.SEED)
        self.assertEqual(len(slots), study.SETTINGS)
        for saved, learned in zip(self.model['slots'], slots, strict=True):
            self.assertEqual(saved.keys(), learned.keys())
            for k in learned:
                np.testing.assert_allclose(saved[k], learned[k], atol=1.e-7)
        returned = study.recall(model, load, slots, study.SEED)
        self.assertEqual(self.report['recognized'], [s['original'] for s in returned])
        old = json.loads((study.BASE/'av/scores.json').read_bytes())['rows']['stereo_20']
        self.assertEqual(self.report['original']['probe']['summary'], old)

    def test_holds_and_reactions(self):
        rows = self.report['rows']
        self.assertEqual(study.paired(rows['adaptive'], rows['frozen']), self.report['comparison'])
        for mode, row in rows.items():
            reasons = np.array(row['reason']).reshape(3, self.n)
            self.assertEqual(self.lab['scores'][mode], row['summary'])
            for kind, trials in zip(study.KINDS, reasons, strict=True):
                self.assertEqual(row['summary'][kind], (trials == 0).sum())
            real, fake, copy = np.array(row['react']).reshape(3, self.n)
            np.testing.assert_array_equal(real, copy)
            if mode != 'direct':
                self.assertEqual(row['summary']['miss'], self.n-real.sum())
                self.assertEqual(row['summary']['false_alarm'], fake.sum())
            self.assertTrue((np.asarray(row['last'])[np.asarray(row['reason']) == 0]
                             == av_check.END).all())
        self.assertEqual(self.lab['retained'], self.report['original']['probe']['summary']['hits'])
        self.assertEqual(self.report['seed'], study.SEED)
        self.assertEqual(self.lab['n'], self.n)

    def test_replays_match_scored_traces(self):
        validate(self.lab)
        data, packets = study.changed(study.SEED, self.rigs)
        real, _, copy = self.lab['runs']
        for mode in ('adaptive', 'frozen'):
            row = self.report['rows'][mode]
            for j, run in enumerate(self.lab['runs']):
                i = j*self.n
                self.assertEqual(run['hit'], data[5][0])
                self.assertEqual(run['start'], data[4][0])
                np.testing.assert_array_equal(run['pcm'], packets[i])
                self.assertEqual(len(run[mode]['trace']), row['last'][i]+1)
                self.assertEqual(run[mode]['react'], row['react'][i])
                self.assertEqual(run[mode]['reason'], row['reason'][i])
                trace = np.array(run[mode]['trace'])
                self.assertTrue(np.isin(trace[:, 2], np.arange(-20, 21)/4.).all())
            a, b = [np.asarray(r[mode]['trace']) for r in (real, copy)]
            end = min(len(a), len(b), real['start']+av_check.PRIMARY)
            np.testing.assert_array_equal(a[:end, 2:], b[:end, 2:])
            self.assertFalse(np.array_equal(a[real['hit']:end, :2], b[real['hit']:end, :2]))
