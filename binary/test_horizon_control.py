"""068–069. Keep the ablations matched and the imagined paths free of observations."""
from base64 import b64encode
import json
import unittest
from unittest.mock import patch

import numpy as np

from batch_experiment import Ranker
from horizon_analysis import contrasts
from horizon_audit import decode
import horizon_control as ex
from horizon_experiment import SUITE
from horizon_replay import replay
import pend_discover as plant
from study_review import peer_sample


BASE = 15_143_001


class Horizon(unittest.TestCase):
    def test_prefix_and_sustained_opposite_commands(self):
        short = ex.plans('068', BASE, 128)
        long = ex.plans('069', BASE, 128)
        np.testing.assert_array_equal(short, long[:, :8])
        np.testing.assert_array_equal(short[::2, :4], short[1::2, :4])
        self.assertTrue((short[:, :4].min(1) == 0).all() and (short[:, :4].max(1) == 1).all())
        holds = long[:, 4:].reshape(128, 7, 4)
        self.assertTrue((holds == holds[:, :, :1]).all())
        self.assertTrue((holds[::2] != holds[1::2]).all())
        self.assertTrue(((holds[:, 1:, 0] != holds[:, :-1, 0]).sum(1) >= 2).all())
        self.assertEqual(len(np.unique(ex.CONTINUATIONS, axis=0)), 57)

    def test_frozen_before_simulation_and_actual_program_replay(self):
        measure, forecast, encode = ex.measure, ex.forecast, ex.encode
        for study in SUITE.studies:
            events = []
            def observe(*args, **kwargs):
                events.append('test' if kwargs.get('paired') else 'train')
                return measure(*args, **kwargs)

            def locked(*args):
                events.append('predict')
                with patch.object(plant, 'step', side_effect=AssertionError('Simulator access')):
                    return forecast(*args)

            def save(a):
                events.append('save')
                return encode(a)

            with (patch.object(ex, 'measure', side_effect=observe),
                  patch.object(ex, 'forecast', side_effect=locked),
                  patch.object(ex, 'encode', side_effect=save)):
                d = SUITE.block(study, BASE, 16)
            before = 8 if study == '068' else 7
            self.assertEqual(events, ['train', 'predict']+['save']*before+['test']+['save']*(9-before))
            self.assertEqual(d['sizes'], [8]*48)
            self.assertEqual(replay(d['model'])['parameter_bytes'], 1536)
            self.assertEqual(d['comparisons'], 894736 if study == '068' else 2107152)

    def test_changed_observations_only_affect_later_refreshed_forecasts(self):
        observe = ex.measure

        def change(*args, **kwargs):
            actual = observe(*args, **kwargs)
            if kwargs.get('paired'):
                actual[:, 10:, 0] += 900
            return actual

        a = SUITE.block('069', BASE+1, 16)['model']
        with patch.object(ex, 'measure', side_effect=change):
            b = SUITE.block('069', BASE+1, 16)['model']
        self.assertNotEqual(a['observed'], b['observed'])
        for key in ('program', 'state_digest', 'initial', 'actions'):
            self.assertEqual(a[key], b[key])
        for k, value in a['predictions'].items():
            if k == 'refreshed':
                x, y = decode(value, 16, 32), decode(b['predictions'][k], 16, 32)
                np.testing.assert_array_equal(x[:, :11], y[:, :11])
                self.assertTrue((x[:, 11] != y[:, 11]).any())
            else:
                self.assertEqual(value, b['predictions'][k])

    def test_latest_only_in_fitting_and_prediction(self):
        rng = np.random.default_rng(BASE)
        x = rng.integers(-3000, 3001, (256, 16), dtype=np.int32)
        y = rng.integers(-400, 401, (256, 4))
        changed = x.copy()
        changed[:, :12] = 0
        for bins in (8, 32):
            a, b = (ex.rule_memory.fit(z, y, bins=bins, current=True) for z in (x, changed))
            self.assertEqual(a.export(), b.export())
            plan = ex.plans('069', BASE, 16)
            np.testing.assert_array_equal(a.rollout(x[:16], plan), b.rollout(changed[:16], plan))

    def test_paired_history_resolution_and_growth(self):
        def encoded(a):
            return b64encode(a.astype('<i2').tobytes()).decode()
        data = np.zeros((4, 32, 2), np.int64)
        rows = []
        for value in (20, 40):
            variants = {}
            for k, size in [('compact', value), ('current', 50), ('rules', 60), ('fine', 10)]:
                a = data.copy()
                a[:, 4:8] = 5
                a[:, 24:] = size
                if k == 'compact':
                    a[0, 12] = 101
                variants[k] = encoded(a)
            rows.append(dict(study='069', observed=encoded(data), predictions=variants))
        r = contrasts(rows, 4, decode)
        self.assertEqual(r['interaction'], dict(mean=30, se=10))
        self.assertEqual(r['history_gain_32'], dict(mean=20, se=10))
        self.assertEqual(r['growth']['compact'], dict(mean=25, se=10))
        self.assertEqual(list(r['whole_path_through']['compact'].values()), [4, 2, 2, 2])

    def test_settings_and_cpu_costs(self):
        self.assertEqual(json.loads(SUITE.reference.read_text()), {s: SUITE.truth(s) for s in SUITE.studies})
        for s, n, base, i, count in [('068', 128, 16700000, 12, 7157888),
                                      ('069', 32, 16800000, 4, 4214304)]:
            cfg = SUITE.settings(s, 'overnight')
            self.assertEqual((cfg['machines'], cfg['base'], cfg['blocks']), (n, base, 16))
            self.assertEqual(peer_sample(s), i)
            self.assertEqual(SUITE.costs(s)*n, count)

    def test_cuda_comparisons(self):
        try:
            import torch
        except ImportError:
            self.skipTest('PyTorch unavailable')
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        rank = Ranker(torch, True)
        rng = np.random.default_rng(BASE)
        x = rng.integers(-1000, 1000, (128, 16))
        y = rng.integers(-120, 121, (128, 4))
        q = x[:8].repeat(2, axis=0)
        bank = ex.rollout_memory.fit(x, y)
        for s in SUITE.studies:
            actions = ex.plans(s, BASE, 16)
            np.testing.assert_array_equal(ex.fixed_path(bank, y, q, actions, rank),
                                          ex.fixed_path(bank, y, q, actions, None))
            if s == '068':
                np.testing.assert_array_equal(bank.forked(q, actions, rank), bank.rollout(q, actions))
        self.assertEqual(rank.count, (16*(8+32)+8*11)*128)


if __name__ == '__main__':
    unittest.main()
