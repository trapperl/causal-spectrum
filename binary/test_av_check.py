"""Audit causal timing, scoring, and a complete browser replay against Python."""
from base64 import b64decode
from hashlib import sha256
import json
import shutil
import subprocess
from unittest import TestCase, skipUnless
import zlib

import numpy as np

import av_build
import av_check as check
import av_model as policy
import av_train as train
import av_world
import bridge_rig


class Scoring(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = json.loads(av_build.MODEL.read_bytes())

    def test_last_second_and_speed(self):
        z = np.zeros((7, 4))
        z[:4, :2] = [[.18, .18], [-.2, .2], [0, .08-1.e-9], [2*np.pi, 0]]
        z[4:, 2:] = [[20, 6], [26, -5], [-6, 26]]
        for tick, early in [(159, [0, 0]), (160, [2, 0]), (310, [2, 0]), (311, [2, 3])]:
            np.testing.assert_array_equal(check.judge(z, tick)[1], early+[0, 0, 1, 1, 1])

    def test_batch_is_a_stream_of_real_frames(self):
        n, seed = 4, 8795
        z, site, sign, strength, start, impact, *_ = check.setup(n, seed)
        row = 1
        agent = policy.Controller(self.model)
        observed = []
        def trace(t, see, rgb, sound, estimate, state):
            nonlocal z
            self.assertEqual(see[row], not (start[row] <= t < start[row]+20))
            self.assertEqual(see.sum(), 0 if rgb is None else len(rgb))
            frame = rgb[see[:row].sum()] if see[row] else None
            u = agent.act(frame, sound[row])
            np.testing.assert_allclose(estimate[row], agent.estimate, atol=1.e-9)
            np.testing.assert_allclose(state[row], z[row], atol=1.e-10)
            if t+1 == impact[row]:
                u0 = av_world.impulse(site[row], sign[row], strength[row])
                z[row] = av_world.strike(z[row], site[row], u0)
            z[row] = bridge_rig.plant(z[row], u)
            if policy.features(sound[row]).any():
                observed.append(t)
        r = check.run(self.model, n, seed, 'stereo', 20, trace)
        self.assertEqual(observed, [impact[row]])
        self.assertEqual(r['last'][row], 360)
        self.assertTrue(np.isfinite(r['error'][row]))

    def test_scorebook(self):
        scores = json.loads((train.OUT/'scores.json').read_bytes())
        self.assertEqual(scores['sha256'], sha256(av_build.MODEL.read_bytes()).hexdigest())
        n = scores['n']
        _, site, _, strength, start, impact, *_ = check.setup(n, scores['seed'])
        self.assertEqual((n, scores['seed']), (train.N, train.SEED))
        rows = scores['rows']
        self.assertEqual(set(rows), {f'{m}_{g}' for m, g in check.ARMS})
        for (mode, gap) in check.ARMS:
            r = rows[f'{mode}_{gap}']
            code = np.array(list(r['outcome']), int)
            self.assertEqual(len(code), n)
            self.assertEqual(np.bincount(code, minlength=4).tolist(), [r['hits']]+r['failures'])
            self.assertEqual(r['by_site'], [sum((code == 0) & (site == s)) for s in (0, 1)])
            self.assertEqual(r['by_strength'], [sum((code == 0) & ((4*strength).astype(int) == i))
                                                for i in range(4)])
            last = np.array(r['ticks'])
            self.assertTrue((last[code == 0] == check.END).all())
            self.assertEqual(r['before_hit'], sum(last >= impact))
            self.assertEqual(r['dark_n'], sum(last >= start+gap-1) if gap else 0)
        self.assertEqual(train.paired(rows['stereo_20'], rows['muted_20']), scores['primary'])
        self.assertEqual(train.paired(dict(outcome='0001'), dict(outcome='1111'))['p'], .25)
        self.assertEqual(train.paired(dict(outcome='0011'), dict(outcome='1100'))['p'], 1)


@skipUnless(shutil.which('node'), 'Node.js required for browser engine comparison')
class Browser(TestCase):
    def test_every_sensor_packet_and_motor_decision(self):
        script = av_build.build().split('<script>')[1].split('/* END OF ENGINE */')[0]
        script += """
const records=[];
for(const options of [{},{site:'elbow',side:-1,seed:44,hearing:'swapped'}]){
    const s=AV.start(DATA,options), packets=[], steps=[];
    while(true){
        packets.push(...s.audio.map(x=>Buffer.from(x)));
        if(s.frame) packets.push(Buffer.from(s.frame));
        steps.push([!!s.frame,s.nextCommand,s.estimate,s.z]);
        if(s.done) break;
        AV.step(s);
    }
    const {site,side,strength,impact,blankStart,gap,peak,success}=s;
    records.push({site,side,strength,impact,blankStart,gap,peak,success,steps,
        raw:require('zlib').deflateSync(Buffer.concat(packets)).toString('base64')});
}
console.log(JSON.stringify(records));
"""
        output = subprocess.check_output(['node'], input=script.encode())
        for run in json.loads(output):
            agent = policy.Controller.load(av_build.MODEL)
            data = memoryview(zlib.decompress(b64decode(run['raw'])))
            z = np.array(run['steps'][0][3])
            site = int(run['site'] == 'tip')
            peak = 0.
            for t, (visible, command, estimate, actual) in enumerate(run['steps']):
                self.assertEqual(visible, not (0 <= t-run['blankStart'] < run['gap']))
                sound = np.frombuffer(data[:320], 'i1').reshape(2, 160)
                data = data[320:]
                image = None
                if visible:
                    image = np.frombuffer(data[:12288], 'u1').reshape(64, 64, 3)
                    data = data[12288:]
                self.assertEqual(agent.act(image, sound), command)
                np.testing.assert_allclose(estimate, agent.estimate, atol=1.e-9)
                # Compare the physical integrators one transition at a time.
                # Open-loop roundoff grows exponentially near the unstable
                # equilibrium. The controller above never gets reset.
                np.testing.assert_allclose(z, actual, rtol=0, atol=1.e-12)
                z = np.array(actual)
                angle, failed = check.judge(z[None], t)
                peak = max(peak, angle[0])
                if failed[0]:
                    self.assertEqual(t+1, len(run['steps']))
                if t+1 == run['impact']:
                    impulse = av_world.impulse(site, run['side'], run['strength'])
                    z = av_world.strike(z, site, impulse)
                z = bridge_rig.plant(z, command)
            self.assertEqual(len(data), 0)
            self.assertEqual(run['success'], bool(t == 360 and not failed[0]))
            self.assertAlmostEqual(peak, run['peak'], places=9)
