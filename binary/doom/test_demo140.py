"""Local demo selection with synthetic CSDOOM1 and CS-E1M1-1 recordings."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from binary.doom import demo140, experiment, record, stream
from binary.doom.engine import PCM_SHAPE, RGB_SHAPE


class DemoTests(unittest.TestCase):
    wad = "a" * 64

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / "demos"

    def archive(self, size=2, ending="exit", move=True, **changes):
        info = dict(map="E1M1", mode="imported", wad_sha256=self.wad, seed=1,
                    skill=1, version="1.3.3")
        path = self.root / "local.av.gz"
        path.unlink(missing_ok=True)
        obs = np.zeros(RGB_SHAPE, np.uint8), np.zeros(PCM_SHAPE, np.int16)
        with stream.recording(path, dict(info, **changes)) as append:
            for i in range(size):
                append(7 + i*4, obs, ("MOVE_FORWARD",) if move else (),
                       ending if i == size-1 else "playing")
        return path

    def raw(self, player):
        path = self.root / "local.stream"
        meta = dict(campaign=True, game="Doom shareware 1.9", sha256=self.wad,
                    level="E1M1", buttons=["MOVE_FORWARD"], tics=4, seed=1,
                    skill=1, engine="1.3.3", player=player)
        writer = record.Writer(path, meta)
        for now in (0, 4, 8):
            if now:
                writer.put(record.CONTROL, now-4, now, now, b"\x01\x04")
            for source in (record.SIGHT, record.SOUND):
                start = now if source == record.SIGHT else max(0, now-4)
                raw = None if now == 8 else bytes(record.SIZES[source])
                writer.put(source, start, now, now, raw)
        writer.close()
        stream.save(path.with_suffix(".outcome"), dict(meta, steps=[
            dict(step=0, end=4, ending="running", reward=0),
            dict(step=1, end=8, ending="exit", reward=1)]))
        return path

    def reject(self, path):
        with self.assertRaises(ValueError):
            demo140.prepare_demo(path, self.folder, self.wad)
        self.assertFalse(list(self.folder.glob("*")))

    def test_original_import_without_player_and_exact_length(self):
        self.reject(self.archive(size=2))
        path = self.archive(size=551)
        before = stream.digest(path)
        saved = demo140.prepare_demo(path, self.folder, self.wad)
        self.assertEqual(list(self.folder.iterdir()), [saved])
        self.assertEqual(before, stream.digest(saved))
        self.assertEqual(before, stream.digest(path))
        with self.assertRaises(ValueError):
            demo140.prepare_demo(path, self.folder, self.wad)
        self.assertEqual(before, stream.digest(saved))

    @patch.object(demo140, "DECISIONS", 2)
    def test_human_pair_and_training_loader(self):
        self.reject(self.raw("probe"))
        path = self.raw("human")
        outcome = path.with_suffix(".outcome")
        before = [stream.digest(p) for p in (path, outcome)]
        saved = demo140.prepare_demo(outcome, self.folder, self.wad)
        data, sources = experiment.local_sessions(saved.parent, self.wad,
                                                   dict(vision="grid", audio=True))
        self.assertEqual(sources, [stream.digest(saved)])
        self.assertEqual([step.status for step in data[0]], ["playing", "exit"])
        self.assertEqual(before, [stream.digest(p) for p in (path, outcome)])

    @patch.object(demo140, "DECISIONS", 2)
    def test_require_single_moving_human_exit(self):
        self.reject(self.root)
        for changes in (dict(move=False), dict(size=3), dict(mode="model"),
                        dict(player="probe"), dict(wad_sha256="b"*64),
                        dict(ending="ambiguous"), dict(ending="death"),
                        dict(ending="timeout"), dict(ending="cut")):
            with self.subTest(changes=changes):
                self.reject(self.archive(**changes))
        path = self.archive()
        path.write_bytes(path.read_bytes() * 2)
        self.reject(path)
        path = self.archive(mode="human")
        saved = demo140.prepare_demo(path, self.folder, self.wad)
        self.assertEqual(stream.header(saved)["mode"], "human")


if __name__ == "__main__":
    unittest.main()
