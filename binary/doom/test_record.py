"""Equipment checks for the recorder. Set DOOM_IWAD to also check the original Hangar level."""
import os
from importlib.util import find_spec
from pathlib import Path
import tempfile
import time
import unittest

if __package__:
    from . import record as R
else:
    import record as R


class Files(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = str(Path(self.dir.name, "x"))

    def test_missing_silent_and_delayed(self):
        out = R.Writer(self.path, {})
        silent = bytes(R.SIZES[R.SOUND])
        out.put(R.SOUND, 0, 4, 4, silent)
        out.put(R.SOUND, 4, 8, 8, None)
        out.put(R.SIGHT, 4, 4, 12, bytes(R.SIZES[R.SIGHT]))      # arrives two decisions late
        out.close()
        rows = list(R.packets(self.path))[1:]
        self.assertEqual(rows[0][4], silent)
        self.assertIsNone(rows[1][4])
        self.assertEqual([p[0] for p in R.visible(self.path, 8)], [R.SOUND, R.SOUND])
        self.assertEqual(len(R.visible(self.path, 12)), 3)

    def test_rejects_damage(self):
        out = R.Writer(self.path, {})
        with self.assertRaises(ValueError):
            out.put(R.SIGHT, 0, 0, 0, b"short")
        out.put(R.CONTROL, 0, 4, 4, b"\1\4")
        out.close()
        Path(self.path).write_bytes(Path(self.path).read_bytes()[:-1])
        with self.assertRaises(ValueError):
            list(R.packets(self.path))

    def test_refuses_unknown_game(self):
        Path(self.path).write_bytes(b"IWAD not the original")
        with self.assertRaises(SystemExit):
            R.open_game(self.path)

    def test_endings(self):
        class Fake:
            def __init__(self, done, dead, late, reward):
                self.v = done, dead, late, reward
            is_episode_finished = lambda s: s.v[0]
            is_player_dead = lambda s: s.v[1]
            is_episode_timeout_reached = lambda s: s.v[2]
            get_last_reward = lambda s: s.v[3]
        cases = {(0, 0, 0, 0): "running", (1, 0, 0, 1): "exit", (1, 1, 0, 0): "death",
                 (1, 0, 1, 0): "timeout", (1, 0, 0, 0): "ambiguous", (1, 1, 0, 1): "death"}
        for given, want in cases.items():
            self.assertEqual(R.ending(Fake(*given)), want)


@unittest.skipUnless(find_spec("vizdoom"), "ViZDoom is required for a live recording")
class Live(unittest.TestCase):
    iwad = None

    def record(self, name, choose=None, steps=60):
        game, info = R.open_game(self.iwad, seed=7)
        try:
            began = time.perf_counter()
            end = R.play(game, info, name, choose or R.explorer(info["buttons"], 7), steps)
            return info, end, (time.perf_counter() - began) * 1000 / steps
        finally:
            game.close()

    def test_recording(self):
        with tempfile.TemporaryDirectory() as d:
            a, b, c = (str(Path(d, x)) for x in "abc")
            info, end, ms = self.record(a)
            self.record(b)
            self.assertEqual(Path(a + ".stream").read_bytes(), Path(b + ".stream").read_bytes(), "the same buttons must replay the same bytes")
            rows = list(R.packets(a + ".stream"))
            sight = [p for p in rows[1:] if p[0] == R.SIGHT and p[4]]
            sound = [p for p in rows[1:] if p[0] == R.SOUND and p[4]]
            self.assertGreater(len({p[4] for p in sight}), 10, "the picture never changes")

            # Fire repeatedly: both channels must carry sound.
            fire = [int(x == "ATTACK") for x in info["buttons"]]
            self.record(c, lambda step, *_: fire if step % 8 == 4 else [0] * len(fire), 40)
            heard = b"".join(p[4] for p in list(R.packets(c + ".stream"))[1:] if p[0] == R.SOUND and p[4])
            wave = memoryview(heard).cast("h")
            self.assertTrue(any(wave[::2]) and any(wave[1::2]), "a channel is silent")

            # Rewards and endings must stay out of what the player can read.
            self.assertEqual({p[0] for p in rows[1:]}, {R.SIGHT, R.SOUND, R.CONTROL})
            print(f"\n{info['game']} {info['level']}: {len(sight)} frames, {len(sound)} sounds, {ms:.0f} ms per decision, "
                  f"{Path(a + '.stream').stat().st_size / 1e6 / len(sight) * 35 / R.TICS:.2f} MB per game second, ended {end}")


    def test_human_window(self):
        """Keys become buttons, and replaying those buttons without a window gives the same bytes."""
        os.environ.update(SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy")
        if __package__:
            from . import human as H
        else:
            import human as H
        with tempfile.TemporaryDirectory() as d:
            game, info = R.open_game(self.iwad, seed=5)
            player = H.Player(game, info["buttons"], pace=False)
            pg, script = H.pygame, {}
            script[2] = [(pg.KEYDOWN, pg.K_w), (pg.KEYDOWN, pg.K_SPACE), (pg.KEYUP, pg.K_SPACE)]
            script[20] = [(pg.KEYUP, pg.K_w), (pg.KEYDOWN, pg.K_LEFT)]
            script[40] = [(pg.KEYDOWN, pg.K_ESCAPE)]

            def choose(step, *seen):
                for kind, key in script.get(step, []):
                    pg.event.post(pg.event.Event(kind, key=key))
                return player.choose(step, *seen)
            R.play(game, info, str(Path(d, "a")), choose, 100, player.watch)
            game.close()
            rows = [p[4] for p in list(R.packets(str(Path(d, "a.stream"))))[1:] if p[0] == R.CONTROL]
            on = lambda k: {b for b, v in zip(info["buttons"], rows[k]) if v}
            self.assertEqual([len(rows), on(1), on(2), on(3), on(25)], [40, set(), {"MOVE_FORWARD", "ATTACK"}, {"MOVE_FORWARD"}, {"TURN_LEFT"}])
            game, _ = R.open_game(self.iwad, seed=5)
            R.play(game, info, str(Path(d, "b")), lambda step, *_: rows[step][:-1] if step < len(rows) else None, 100)
            game.close()
            self.assertEqual(Path(d, "a.stream").read_bytes(), Path(d, "b.stream").read_bytes())


@unittest.skipUnless(os.environ.get("DOOM_IWAD"), "no original Doom game file supplied")
class Hangar(Live):
    iwad = os.environ.get("DOOM_IWAD")


if __name__ == "__main__":
    unittest.main()
