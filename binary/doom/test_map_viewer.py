"""Synthetic, asset-free checks of the private map replay export."""

import json
import unittest

from binary.doom.map_viewer import render


def event(step=1, **changes):
    fields = dict(x=-17, y=0, heading=255, node=0, step=step, known=1,
                  loop=False, escape=False, goal=-1, policy="route")
    return dict(fields, **changes)


def data(html):
    payload = html.split("policies, rows] = ", 1)[1]
    return json.JSONDecoder().raw_decode(payload)[0]


class MapViewerTests(unittest.TestCase):
    def test_projection_in_order_and_flags(self):
        events = [event(raw=b"camera data", path="private.wad"),
                  event(2, x=23, y=-99, heading=64, node=1, known=2, goal=0, escape=True),
                  event(3, loop=True, known=2, policy="new_route"),
                  event(4, loop=True, escape=True, known=2)]
        html = render(events)
        self.assertNotIn("private.wad", html)
        self.assertEqual(data(html), ["Hangar", "", ["route", "new_route"], [
            [-17, 0, 255, 0, 0, -1, 1, 0],
            [23, -99, 64, 1, 2, 0, 2, 0],
            [-17, 0, 255, 0, 1, -1, 2, 1],
            [-17, 0, 255, 0, 3, -1, 2, 0]]])

    def test_region_timeline_carries_uncertainty_and_distinguishes_revisits(self):
        sample = event(kind="doorway", possible=2, confident=False, changed=True)
        html = render([sample])
        self.assertEqual(data(html)[-1][0][8:], ["doorway", 2, False, True])
        self.assertIn(">Revisits<", html)
        self.assertNotIn(">Correction<", html)
        for rows in ([sample, event(2)], [dict(sample, possible=5)], [dict(sample, changed=1)]):
            with self.assertRaises(ValueError):
                render(rows)

    def test_labels_are_text(self):
        attack = '</script><script>alert("injected")</script>\u2028<&'
        html = render([event(policy=attack)], title=attack, outcome=attack)
        self.assertEqual(html.count("</script>"), 1)
        self.assertNotIn("innerHTML", html)
        self.assertEqual(data(html)[:3], [attack, attack, [attack]])

    def test_complete_episode_stays_small_and_offline(self):
        html = render([event(i, x=8462*i, y=-1721*i, node=i-1, known=i,
                             policy="toward_exit", goal=i-2) for i in range(1, 5251)])
        self.assertLess(len(html.encode()), 500 * 1024)
        self.assertEqual(len(data(html)[-1]), 5250)
        self.assertIn("default-src 'none'", html)
        self.assertNotIn(" src=", html)
        for control in ("seek", "speed", "play", "restart", "map"):
            self.assertIn(f'id="{control}"', html)

    def test_refuse_incomplete_or_misleading_timeline(self):
        for rows in ([], [event(2)], [event(), event(3)], [event(heading=256)],
                     [event(x=2**53)], [event(goal=-2)], [event(policy={"extra": 1})]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                render(rows)


if __name__ == "__main__":
    unittest.main()
