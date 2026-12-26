"""Asset-free tests for sparse audiovisual estimates and learned loss risk."""

import json
import unittest

import numpy as np

from .landmarks144 import RouteMap, context, distance, sample
from .test_model import observation


def trail(*levels):
    return [sample(observation(v)) for v in levels]


class LandmarkTests(unittest.TestCase):
    def test_sensor_extremes_and_exclusion_of_lower_screen(self):
        frame, pcm = observation(255)
        pcm[:, 0], pcm[:, 1] = -32768, 32767
        value = sample((frame, pcm))
        self.assertEqual(value[:35], (255,)*35)
        self.assertEqual(value[35:], (160, 150, 127, 128, 95))
        self.assertTrue(all(type(x) is int for x in value))
        frame[160:] = 0
        self.assertEqual(value, sample((frame, pcm)))
        frame[:40, :40] = 0
        self.assertEqual(sample((frame, pcm))[:32], (0,)+(255,)*31)
        with self.assertRaises(ValueError):
            sample((frame, None))
        with self.assertRaises(ValueError):
            sample((frame, pcm.astype(np.uint16)))

    def test_recent_history_and_integer_distance(self):
        black, white = (0,)*40, (255,)*40
        a, b = context([black]), context([white])
        self.assertEqual(distance(a, b), 255)
        self.assertEqual(distance(b, a), 255)
        self.assertEqual(context([black, white]), white+black+black)
        self.assertGreater(distance(a, context([black, white])),
                           distance(a, context([white, black])))
        self.assertEqual(context([white, black, black, black]), a)
        with self.assertRaises(ValueError):
            context([])

    def test_history_disambiguates_duplicate_views_and_detects_slips(self):
        route = RouteMap.fit([(trail(10, 50, 90, 50, 150), True)])
        ambiguous = route.assess(trail(50))
        self.assertTrue(ambiguous["uncertain"])
        self.assertEqual(ambiguous["margin"], 0)
        ahead = route.assess(trail(50, 90, 50))
        self.assertEqual((ahead["place"], ahead["lag"]), (3, -1))
        self.assertFalse(ahead["uncertain"])
        self.assertEqual(route.assess(trail(10, 50, 50, 90))["lag"], 1)
        self.assertTrue(route.assess(trail(250))["uncertain"])

    def test_stereo_changes_location_and_risk_with_identical_images(self):
        frame, right = observation(80, 4096)
        a, b = sample((frame, right)), sample((frame, right[:, ::-1]))
        self.assertEqual(a[:35], b[:35])
        self.assertGreater(distance(context([a]), context([b])), 0)
        route = RouteMap.fit([([a, b], True), ([b, a], False)])
        self.assertEqual(route.assess([a])["risk"], 0)
        lost = route.assess([b])
        self.assertEqual((lost["place"], lost["risk"], lost["error"]), (1, 100, 0))

    def test_risk_uses_visible_history_and_handles_truncated_runs(self):
        runs = [(trail(10, 50, 90), True), (trail(10, 50, 240), False),
                (trail(10), False)] * 32
        route = RouteMap.fit(runs)
        self.assertEqual(route.assess(trail(10))["risk"], 66)
        self.assertEqual(route.assess(trail(10, 50))["risk"], 50)
        self.assertEqual(route.assess(trail(10, 50, 90))["risk"], 0)
        self.assertEqual(route.assess(trail(10, 50, 240))["risk"], 100)
        self.assertEqual(RouteMap.fit(reversed(runs)).assess(trail(10)),
                         route.assess(trail(10)))

    def test_frozen_medians_survive_outliers_and_reload(self):
        runs = [(trail(80, 80, 80), True)]*2 + [(trail(180, 240, 50), True)]
        route = RouteMap.fit(runs)
        saved = json.dumps(route.to_dict())
        loaded = RouteMap.from_dict(json.loads(saved))
        for n in (1, 3, 12):
            state = loaded.assess(trail(*([80]*n)))
            self.assertEqual(state, route.assess(trail(*([80]*n))))
            self.assertTrue(state["uncertain"])
            self.assertEqual(state["error"], 0)
            self.assertEqual(json.loads(json.dumps(state)), state)
        self.assertEqual(json.dumps(loaded.to_dict()), saved)
        with self.assertRaises(ValueError):
            RouteMap.fit([(trail(13), False)])


if __name__ == "__main__":
    unittest.main()
