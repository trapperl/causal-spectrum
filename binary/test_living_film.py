"""Local fixtures only. These generated poses never enter experiment 059."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

import living_film as film


def fixture():
    data = dict(dt=.02, segments=[])
    angles = [[math.pi*(1-j/100), math.sin(j/10)] for j in range(161)]
    for i, (phase, outcome) in enumerate([('Swing up', None), ('Hold', 'Missed'),
                                          ('Watch for change', None), ('Swing up', None),
                                          ('Hold', 'Settled')]):
        data['segments'].append(dict(
            note='Model update' if i == 3 else '',
            phase=phase, outcome=outcome, attempt=(1, 1, None, 2, 2)[i],
            path=angles[i*32:i*32+33], torque=[5*math.sin(j*.3) for j in range(32)],
            speed=4 if i == 2 else 1,
            lengths=[.4, .3] if i < 2 else [[.4, .26]]*33,
            mass=.3 if i < 2 else [.4]*33,
            events=[] if i != 2 else [dict(kind='change', step=0, label='Changed'),
                                       dict(kind='detect', step=12, label='Detected')]))
    return data


class TestFilm(unittest.TestCase):
    def test_coordinates_relative_elbow_and_scale(self):
        data = fixture()
        data['segments'][0]['path'][1] = [math.pi/2, -math.pi/2]
        tape = film.Tape(data)
        scale = (film.CENTER-41)/.7
        np.testing.assert_allclose(tape.pose[0]-film.CENTER, [[0, .4*scale], [0, .7*scale]], atol=1.e-8)
        np.testing.assert_allclose(tape.pose[1]-film.CENTER,
                                   [[.4*scale, 0], [.4*scale, -.3*scale]], atol=1.e-8)
        np.testing.assert_allclose(tape.angle[1], [90, 0])
        self.assertEqual(tape.total, 160)
        self.assertEqual(tape.segments[3]['note'], 'Model update')
        self.assertEqual(tape.seconds, 3.2)
        self.assertEqual(len(tape.pose), 161)
        np.testing.assert_allclose(tape.lengths[63:65], [[.4, .3], [.4, .26]])
        self.assertGreater(tape.radius[64], tape.radius[63])
        self.assertEqual([tape.changes[0][0], tape.detections[0][0]], [64, 76])

    def test_schedule_includes_failures_and_exact_time(self):
        tape = film.Tape(fixture())
        for fps in (25, 50):
            seq = list(tape.schedule(fps))
            turns = [(i, s['outcome'], n) for kind, i, s, n in seq if kind == 'result']
            self.assertEqual(turns, [(64, 'Missed', fps), (160, 'Settled', fps)])
            live = [i for kind, i, s, _ in seq if kind == 'run']
            self.assertEqual(live, sorted(set(live)))
            self.assertEqual(len(live), round(2.72*fps))
            self.assertEqual((seq[0][0], seq[-1][0], seq[-1][1]), ('intro', 'end', 160))

    def test_reject_bad_data_or_implicit_reset(self):
        for field, bad in [('torque', [0]), ('torque', [5.1]*32), ('lengths', [1, 0]),
                           ('mass', float('nan')), ('events', [dict(step=33)]),
                           ('path', [[1, 0]]*33), ('speed', 0), ('outcome', 'Unknown')]:
            data = fixture()
            data['segments'][1][field] = bad
            with self.subTest(field=field), self.assertRaises(ValueError):
                film.Tape(data)

    def test_optional_deps_exit_codes(self):
        output = io.StringIO()
        with patch.object(sys, 'argv', ['living_film.py', '--check']), redirect_stdout(output), \
                patch.dict(sys.modules, {'PIL': None}):
            self.assertEqual(film.main(), 0)
        self.assertFalse(json.loads(output.getvalue())['available'])
        error = io.StringIO()
        with patch.object(sys, 'argv', ['living_film.py', '--tape', 'input', '--out', 'movie.mp4']), \
                patch.object(Path, 'read_text', return_value=json.dumps(fixture())), \
                patch.object(film, 'check', return_value=dict(available=False, reason='no encoder')), \
                redirect_stderr(error):
            self.assertEqual(film.main(), 1)
        self.assertEqual(json.loads(error.getvalue())['status'], 'failed')

    def test_render_cards_if_available(self):
        status = film.check()
        self.assertTrue(status['reason'])
        if status['available']:
            tape = film.Tape(fixture())
            renderer = film.Film(tape)
            for mode, i, seg, _ in tape.schedule(25):
                if mode != 'run' or i == 80:
                    frame = renderer.frame(mode, i, seg)
                    self.assertEqual(frame.size, (1280, 720))
                    self.assertEqual(frame.mode, 'RGB')


if __name__ == '__main__':
    unittest.main()
