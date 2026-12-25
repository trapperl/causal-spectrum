"""Recompute the paired ledgers, cross-machine replay and scored UI cases."""
import json
import shutil
import subprocess
from unittest import TestCase, skipUnless

import numpy as np

import bridge_adapt as online
import bridge_build
import bridge_model as model
import bridge_replay as replay
import bridge_sessions as sim
import bridge_train as primary
import bridge_transfer as transfer


ROOT = primary.ROOT


def read(name):
    return json.loads((ROOT/name).read_bytes())


class Transfer(TestCase):
    def test_reweighting(self):
        prior = np.ones((2, 5), int)
        p = np.array([[0, 2500, 3900, 0, 4096]]*2)
        updated = online.revise(prior, p, np.array([1, model.UNKNOWN]))
        self.assertTrue(np.array_equal(updated[1], prior[1]))
        self.assertGreater(updated[0, 2], updated[0, 1])
        self.assertGreaterEqual(updated.min(axis=1)[0], 64)
        self.assertLessEqual(updated[0].sum(), 65536)
        for _ in range(32):
            updated = online.revise(updated, p, np.array([0, 0]))
        self.assertGreater(updated[0, 0], updated[0, 4])
        self.assertGreaterEqual(updated.min(), 64)

    def test_adaptive_workflow(self):
        workflow = read('workflow.json')
        self.assertEqual(replay.audit(workflow), dict(rig_commands=260, lamp_commands=64,
                         settled=True, goals=29, replay_after_switch=True, replay_after_restart=True))
        workflow['lamps']['events'][0][4] ^= 1
        with self.assertRaises(ValueError):
            replay.audit(workflow)

    def test_ledgers(self):
        a, b = read('sessions.json'), read('adapt/sessions.json')
        self.assertEqual(tuple(a['modes']), model.MODES)
        self.assertEqual(tuple(b['modes']), transfer.MODES)
        self.assertEqual(len(a['blocks']), 16)
        self.assertEqual(len(b['blocks']), 16)
        self.assertEqual(primary.summarize(a['blocks']), read('scores.json'))
        self.assertEqual(transfer.summary(b['blocks']), read('adapt/scores.json'))
        self.assertEqual(read('model.json')['rig'], read('adapt/model.json')['rig'])

    def test_recompute_first_blocks(self):
        rig = read('model.json')['rig']
        fitted, ledger = primary.block(rig, 0)
        self.assertEqual(fitted, read('model.json'))
        self.assertEqual(ledger, read('sessions.json')['blocks'][0])
        fitted, ledger = transfer.block(rig, 0)
        self.assertEqual(fitted, read('adapt/model.json'))
        self.assertEqual(ledger, read('adapt/sessions.json')['blocks'][0])

    def test_source_assignment(self):
        seed = transfer.TRAIN
        cp, truth, sw = sim.train(read('model.json')['rig'], seed, 0)
        banks = transfer.bank_data(cp, truth, sw, seed, 0)
        self.assertEqual(banks['rig']['adapt'], banks['lamps']['adapt'])
        for i, kind in enumerate(('rig', 'lamps', 'rig', 'lamps')):
            observed, _ = sim.practice(cp, truth, sw, kind, seed, i, 10+i)
            self.assertEqual(model.counts(observed), cp['bank'][i])
            # Restricted control repeats its own patterns, even for lamps.
            for j, offset in enumerate((0, 2)):
                pattern = offset + int(kind == 'lamps')
                second, _ = sim.practice(cp, truth, sw, kind, seed, pattern, 14+j)
                self.assertEqual(model.counts(second), banks[kind]['restricted'][j+2])

    @skipUnless(shutil.which('node'), 'Requires Node to run the offline controller')
    def test_js_and_python_parity(self):
        for mode in ('shared', 'local', 'more', 'other', 'none', 'persist', 'adapt'):
            session = replay.record(mode=mode)
            if mode == 'adapt':
                stored = read('workflow.json')
                for kind in ('rig', 'lamps'):
                    self.assertEqual(stored[kind]['score'], session[kind]['score'])
                    self.assertEqual(len(stored[kind]['events']), len(session[kind]['events']))
            replay.audit(session)

    @skipUnless(shutil.which('node'), 'Requires Node to replay all 32 scored cases')
    def test_browser_session_scores(self):
        data, js = bridge_build.bundle()
        program = 'const DATA='+data+';\n'+js+"""
        const output={};
        for(const kind of ['rig','lamps']){
          output[kind]=[];
          for(const mode of ['adapt','restricted']){
            const scores=[];
            for(let i=1;i<=32;i++){
              const s=Bridge.start(DATA,kind,mode,i,'peer');
              while(!s.done)Bridge.step(s);
              scores.push(kind==='rig'?Number(s.success):s.wins);
            }
            output[kind].push(scores);
          }
        }
        console.log(JSON.stringify(output));
        """
        actual = json.loads(subprocess.check_output(['node'], input=program, text=True, timeout=45))
        first = read('adapt/sessions.json')['blocks'][0]
        for kind in actual:
            self.assertEqual(actual[kind], first[kind]['peer'][:2])
