"""Synthetic pairs in the CSDOOM1 recorder's actual wire format."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from binary.doom import record as rec, stream
from binary.doom.import_stream import convert


class ImportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name) / "session.stream"
        self.dest = self.src.with_name("out.av.gz")
        self.wad = "a" * 64
        self.info = dict(campaign=True, game="Doom shareware 1.9", sha256=self.wad,
                         level="E1M1", buttons=["MOVE_FORWARD", "ATTACK"],
                         tics=4, seed=12, skill=1, engine="1.3.3")

    def write(self, status="running", control=b"\x01\x00\x04", arrival=4, **changes):
        info = dict(self.info, **changes)
        out = rec.Writer(self.src, info)
        for i in range(3):
            now = i * 4
            missing = i == 2 and status != "running"
            if i:
                out.put(rec.CONTROL, now - 4, now, arrival if i == 1 else now,
                        control if i == 1 else b"\x00\x01\x04")
            for kind in (rec.SIGHT, rec.SOUND):
                raw = bytes([10 * i + kind]) * rec.SIZES[kind]
                start = max(now - 4, 0) if kind == rec.SOUND else now
                out.put(kind, start, now, now, None if missing else raw)
        out.close()
        steps = [dict(step=0, end=4, ending="running", reward=0.0),
                 dict(step=1, end=8, ending=status, reward=1.0 if status == "exit" else 0.0)]
        self.outcomes(dict(info, steps=steps))

    def outcomes(self, obj):
        self.src.with_suffix(".outcome").write_text(json.dumps(obj), encoding="utf-8")

    def reject(self):
        with self.assertRaises(ValueError):
            convert(self.src, self.dest, self.wad)
        self.assertFalse(self.dest.exists())

    def test_actions_use_only_preceding_observations(self):
        self.write()
        before = stream.digest(self.src)
        self.assertEqual(convert(self.src, self.dest, self.wad), 2)
        self.assertEqual(stream.header(self.dest)["mode"], "imported")
        self.assertEqual(stream.digest(self.src), before)
        for i, (tic, (rgb, pcm), buttons, status) in enumerate(stream.packets(self.dest)):
            self.assertEqual(tic, i * 4)
            self.assertEqual(rgb.tobytes(), bytes([10*i+1]) * rec.SIZES[rec.SIGHT])
            self.assertEqual(pcm.tobytes(), bytes([10*i+2]) * rec.SIZES[rec.SOUND])
            self.assertEqual(buttons, (("MOVE_FORWARD",), ("ATTACK",))[i])
            self.assertEqual(status, ("playing", "cut")[i])

    def test_terminal_and_missing_pairs(self):
        self.write(status="exit")
        convert(self.src, self.dest, self.wad)
        self.assertEqual([s for _, _, _, s in stream.packets(self.dest)], ["playing", "exit"])

    def test_bad_recording(self):
        for changes in (dict(level="E1M2"), dict(campaign=False), dict(sha256="b" * 64),
                        dict(control=None), dict(control=b"\x01\x04"),
                        dict(control=b"\x01\x02\x04"), dict(control=b"\x00\x01\x03"),
                        dict(arrival=8), dict(buttons=["ATTACK", "ATTACK"])):
            self.write(**changes)
            self.reject()
        self.write()
        self.src.write_bytes(self.src.read_bytes()[:-1])
        self.reject()

    def test_outcome_alignment_terminal_consistency(self):
        self.write()
        for index, changes in [(0, dict(ending="exit", reward=1)), (1, dict(ending="exit")),
                               (1, dict(ending="death")), (0, dict(reward=1)),
                               (1, dict(end=7)), (1, dict(ending="other")), (0, dict(step=1))]:
            steps = [dict(step=i, end=(i+1)*4, ending="running", reward=0) for i in range(2)]
            steps[index].update(changes)
            self.outcomes(dict(self.info, steps=steps))
            self.reject()
        self.outcomes(dict(self.info, steps=[dict(step=0, end=4, ending="exit", reward=1)]))
        self.reject()
        self.outcomes(dict(self.info, steps=[]))
        self.reject()


if __name__ == "__main__":
    unittest.main()
