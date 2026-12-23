"""Replay every browser demonstration against the experiment 011 CPU policy."""
import json
from pathlib import Path
import shutil
import subprocess
import unittest

import numpy as np

import bridge_control as control
from bridge_experiment import draw
import world_model


ROOT = Path(__file__).resolve().parent
BASE = 1298100
MODES = ('partial_dp', 'partial_myopic', 'last_seen')


def _reference():
    panel = draw(BASE, 64)
    model = (ROOT/'bridge-results'/'model.json').read_text(encoding='utf-8')
    grid = np.broadcast_to(np.arange(256), (1, 4, 256))
    predicted = world_model.predict(world_model.loads(model), grid)[0]
    starts = panel['reserved'][0]
    def tape(part, choices):
        rng = np.random.default_rng([11901, BASE, part])
        return rng.choice(choices, size=(16, 4096))[:, :64]
    targets, visible, blind = tape(3, 16), tape(4, control.PAIRS), tape(5, 4)
    source = dict(model=json.loads(model), truth=panel['truth'][0].tolist(),
                  starts=starts.tolist(), targets=targets.tolist(), visible=visible.tolist())
    def expand(table):
        return table.reshape(4, 16, 16).transpose(1, 0, 2)[starts >> 4]
    truth, learned = expand(panel['truth'][0]), expand(predicted)
    scores = control.planning(truth, learned, starts & 15, targets, visible, blind)
    return source, scores, truth, learned, starts & 15, targets, visible


@unittest.skipUnless(shutil.which('node'), 'Optional Node.js tracking lab cross-check')
class TrackingLabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        page = (ROOT/'bridge-lab.html').read_text(encoding='utf-8')
        engine = page.split('<script id="engine">', 1)[1].split('</script>', 1)[0]
        source = engine + '\nconst testModes=' + json.dumps(MODES) + """\n
        const testRuns = {};
        for (const mode of testModes) {
          testRuns[mode] = Array.from({length:64}, (_,i) => {
            const {score,exact,steps} = simulate(i,mode);
            return {score,exact,steps:steps.map(s => ({
              action:s.action, state:s.state, after:s.after, estimate:s.estimate,
              weights:mode==='partial_dp' ? Array.from(s.weights) : undefined
            }))};
          });
        }
        console.log(JSON.stringify({data,runs:testRuns}));
        """
        output = subprocess.run(['node', '-'], input=source, capture_output=True,
                                text=True, timeout=30)
        if output.returncode:
            raise AssertionError(output.stderr[-1500:])
        result = json.loads(output.stdout)
        cls.data, cls.runs = result['data'], result['runs']
        cls.reference = _reference()

    def test_embedded_tapes_and_policy_scores(self):
        data, scores = self.reference[:2]
        for key, expected in data.items():
            self.assertEqual(self.data[key], expected, key)
        for mode in MODES:
            episodes = self.runs[mode]
            self.assertEqual(len(episodes), 64)
            for episode in episodes:
                self.assertEqual(len(episode['steps']), 16)
                self.assertIs(type(episode['score']), int)
                self.assertIs(type(episode['exact']), int)
            self.assertEqual(sum(x['score'] for x in episodes),
                             scores['planning'][mode]['correct'], mode)
            self.assertEqual(sum(x['exact'] for x in episodes),
                             scores['planning_exact'][mode]['correct'], mode)

    def test_stepwise_actions_observations_and_posterior(self):
        _, _, truth, learned, start, targets, visible = self.reference
        values = control.action_values(learned, targets)
        rows = np.arange(64)
        for mode in MODES:
            episodes = self.runs[mode]
            state = start.copy()
            prior = np.ones((64, 16), np.int64)
            last = np.zeros(64, np.int64)
            score = np.zeros(64, np.int64)
            exact = np.zeros(64, np.int64)
            for t, mask in enumerate(visible):
                seen = state & mask
                weights = control._observe(prior, mask, seen, False)
                last = (last & ~mask) | seen
                if mode == 'last_seen':
                    estimate = last
                    action = values[t, rows, :, last].argmax(axis=1)
                else:
                    estimate = weights.argmax(axis=1)
                    q = (values[t] if mode == 'partial_dp' else
                         control.REWARD[learned ^ targets[t, :, None, None]])
                    action = control._weighted_action(q, weights)
                    prior = control._advance(learned, weights, action)
                after = truth[rows, action, state]
                fields = dict(state=state, after=after, estimate=estimate, action=action)
                if mode == 'partial_dp':
                    fields['weights'] = weights
                for key, expected in fields.items():
                    actual = [x['steps'][t][key] for x in episodes]
                    np.testing.assert_array_equal(actual, expected, err_msg=f'{mode}/{t}/{key}')
                score += control.REWARD[after ^ targets[t]]
                exact += after == targets[t]
                state = after
            np.testing.assert_array_equal([x['score'] for x in episodes], score)
            np.testing.assert_array_equal([x['exact'] for x in episodes], exact)


if __name__ == '__main__':
    unittest.main()
