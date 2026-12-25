"""Check the shared decision rule against direct enumeration and sensor evidence."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import bridge_model as m
import bridge_rig
import bridge_sessions as sessions
import world_model


MODEL = Path(__file__).resolve().parents[1]/'results/spectrum/bridge/model.json'


class Memory(unittest.TestCase):
    def test_offline_counts_and_fixed_point_probabilities(self):
        data = [0, 1, 1, 2, 0, 1, 2, 0, 0, 0, 1, 0, 1]
        # Use literal suffixes instead of the rolling base-three update.
        padded = '2'*m.DEPTH+''.join(map(str, data))
        expected = {}
        for i, bit in enumerate(data, m.DEPTH):
            if bit != 2:
                for size in range(m.DEPTH+1):
                    key = str(int('1'+padded[i-size:i], 3))
                    expected.setdefault(key, [0, 0])[bit] += 1
        self.assertEqual(m.counts(data), expected)
        self.assertEqual(m.counts([2]*10), {})
        with self.assertRaises(ValueError):
            m.counts([3])
        actual = m.compile_prob(expected)
        for i in range(m.DEPTH, len(padded)+1):
            p = m.Q/2
            for size in range(m.DEPTH+1):
                a, b = expected.get(str(int('1'+padded[i-size:i], 3)), (0, 0))
                p = int((m.Q*b+2*p)/(2+a+b)+.5)
            self.assertEqual(actual[int(padded[i-m.DEPTH:i], 3)], p)

    def test_independent_histories_and_transfer(self):
        def block(symbol):
            first = m.counts([symbol]*64)
            second = m.counts([1-symbol]*64)
            return dict(first=first, second=second, shuffled=first)
        a, b = block(0), block(1)
        shared = m.combine(a['first'], b['first'])
        self.assertEqual(a['first']['1'], [64, 0])
        self.assertEqual(shared['1'], [64, 64])
        self.assertNotEqual(shared, m.counts([0]*64+[1]*64))
        memory = dict(rig=a, lamps=b, shared=shared)
        rig, panel = (m.tables(memory, kind) for kind in ('rig', 'lamps'))
        np.testing.assert_array_equal(rig['shared'], panel['shared'])
        np.testing.assert_array_equal(rig['other'], panel['local'])
        np.testing.assert_array_equal(panel['other'], rig['local'])
        self.assertLess(rig['local'][-1], m.Q//2)
        self.assertGreater(rig['other'][-1], m.Q//2)
        self.assertEqual(rig['more'][-1], m.Q//2)
        self.assertEqual(len(set(panel['rate'])), 1)


class Interface(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = json.loads(MODEL.read_text())

    def test_reserved_switches_and_goal_witnesses(self):
        with patch.object(world_model, 'fit', wraps=world_model.fit) as fit:
            panel, truth, switches = sessions.panel(18129)
        x, y = fit.call_args.args[:2]
        self.assertFalse(np.isin(x//16, switches).any())
        np.testing.assert_array_equal(y, truth[x//16, x%16, np.arange(4)[:, None]])
        tasks = sessions.puzzles(truth, switches, sessions.stream(7215, 75), 3)
        self.assertEqual(tasks.shape, (32, 3, 3))
        for switch, start, goal in tasks.reshape(-1, 3):
            self.assertIn(switch, switches)
            self.assertNotEqual(start, goal)
            self.assertNotIn(goal, truth[switch, start])
            self.assertIn(goal, truth[switch, truth[switch, start]].ravel())

        # If both actuator predictions are identical, a hidden reversal
        # cannot teach the learner anything, even during calibration.
        def ambiguous(book, kind, state, action, setting):
            self.assertFalse(np.isin(setting, switches).any())
            return np.zeros((len(action), 2), dtype=int)
        with patch.object(m, 'forecast', side_effect=ambiguous):
            symbols, tape = sessions.practice(dict(lamps=panel), truth, switches,
                                              'lamps', 3182, 0, 1)
        self.assertTrue(tape.any())
        self.assertTrue((symbols == m.UNKNOWN).all())

    def test_lamp_losses_and_forecasts(self):
        table = np.asarray(self.model['lamps']['table'])
        state, switch, goal = (np.array(x) for x in ((9, 1, 7), (2, 3, 10), (7, 6, 1)))
        for presses in (1, 2):
            loss = m.cost_lamps(table, state, switch, goal, presses)
            for i, (s, x, g) in enumerate(zip(switch, state, goal, strict=True)):
                for button in range(4):
                    y = table[s, x, button]
                    finals = [y] if presses == 1 else table[s, y]
                    self.assertEqual(loss[i, button], min(int(v ^ g).bit_count() for v in finals))
            p = np.array([0, m.Q//2, m.Q])
            chosen = m.choose(loss, m.BUTTONS ^ 1, p)
            pred = m.forecast(self.model, 'lamps', state, chosen, switch)
            for i, button in enumerate(chosen):
                expected = [(m.Q-p[i])*loss[i, j]+p[i]*loss[i, j ^ 1] for j in range(4)]
                self.assertEqual(button, expected.index(min(expected)))
                normal, reversed_ = table[switch[i], state[i], [button, button ^ 1]]
                np.testing.assert_array_equal(pred[i], [normal, reversed_])
                error = m.errors('lamps', pred[i], np.asarray(reversed_))
                self.assertEqual(m.evidence(error), 2 if normal == reversed_ else 1)

    def test_motor_forecast_and_missing_evidence(self):
        state = np.tile([.1, -.2, .3, -.1], (3, 1))
        u = np.array([-2., .75, 0.])
        forecasts = m.forecast(self.model, 'rig', state, u)
        self.assertEqual(forecasts.shape, (3, 2, 4))
        actual = bridge_rig.plant(state, np.array([-2., -.75, 0.]))
        error = m.errors('rig', forecasts, actual)
        np.testing.assert_allclose(error, ((forecasts[:, :, 2:]-actual[:, None, 2:])**2).sum(-1))
        np.testing.assert_array_equal(m.evidence(error), [0, 1, m.UNKNOWN])

    def test_oracle_isolation_and_inverted_response(self):
        ctl = m.Controller(self.model).start('rig', (2,), ('none', 'oracle', 'shared'))
        state = np.broadcast_to([np.pi, 0., 0., 0.], (3, 2, 4))
        with self.assertRaises(ValueError):
            ctl.act(state, 13)
        actions, p = ctl.act(state, 13, oracle=np.array([0, 1]))
        self.assertNotEqual(actions[0, 0], 0.)
        np.testing.assert_array_equal(actions[1], actions[0]*[1, -1])
        self.assertEqual(actions[2, 0], actions[2, 1])
        self.assertEqual(p[2, 0], p[2, 1])
        with self.assertRaises(ValueError):
            ctl.start('rig').act(state[0, :1], 13, oracle=1)

    def test_other_machine_evidence_changes_the_next_command(self):
        # Repeated reset probes isolate the effect of one observed reversal
        # under the first saved checkpoint's four-swap training schedule.
        ctl = m.Controller(self.model)
        for kind in ('rig', 'lamps'):
            def request():
                if kind == 'rig':
                    return ctl.decide([np.pi, 0., 0., 0.], 13)
                return ctl.decide(0, (int(ctl.lamps[0, 0, 0]), 1), setting=0)

            tests = []
            for last in (0, 1):
                ctl.start(kind, modes=('other',))
                for bit in [0]*m.DEPTH+[last]:
                    response = request()['predictions'][bit]
                    self.assertEqual(ctl.update(response), bit)
                tests.append(request())
            normal, swap = tests
            self.assertLess(normal['probability'], .5)
            self.assertGreater(swap['probability'], .5)
            expected = -normal['command'] if kind == 'rig' else normal['command'] ^ 1
            self.assertNotEqual(normal['command'], swap['command'])
            self.assertEqual(swap['command'], expected)

    def test_goal_switch_replay_and_integrity(self):
        ctl = m.Controller.load(MODEL)
        clean = ctl.dumps()

        def launch(controller):
            controller.start('rig')
            z = [np.pi, 0., 0., 0.]
            history = []
            for tick in range(16):
                choice = controller.decide(z, tick)
                z = bridge_rig.plant(z, choice['command']*(-1 if tick in (7, 8) else 1))
                history.append((choice, controller.update(z)))
            return history

        first = launch(ctl)
        self.assertIn(1, [symbol for _, symbol in first])
        outputs = set()
        for goal in range(16):
            ctl.start('lamps')
            choice = ctl.decide(0, (goal, 1), setting=1)
            outputs.add(choice['command'])
            with self.assertRaises(ValueError):
                ctl.decide(0, (goal, 1), setting=1)
            with self.assertRaises(ValueError):
                ctl.update(16)
            ctl.update(choice['predictions'][0])
            with self.assertRaises(ValueError):
                ctl.update(0)
        self.assertGreater(len(outputs), 1)
        self.assertEqual(clean, ctl.dumps())
        self.assertEqual(first, launch(ctl))
        with TemporaryDirectory() as folder:
            path = Path(folder)/'book.json'
            path.write_text(ctl.dumps())
            self.assertEqual(first, launch(m.Controller.load(path)))
            corrupt = json.loads(clean)
            corrupt['memory']['shared']['1'][0] += 1
            path.write_text(json.dumps(corrupt))
            with self.assertRaises(ValueError):
                m.Controller.load(path)
