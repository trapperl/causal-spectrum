"""Exercise the private two-arm session on synthetic pages only."""

from base64 import b64decode
from collections import Counter
from http.client import HTTPConnection
from io import BytesIO
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from binary import audit152, rate151, rate152, session151, session152 as study


class FixtureJudge:
    def predict(self, images):
        labels = images[:, :10, 0].argmax(axis=1)
        labels[images[:, 17, 0] == 1] = -1
        return labels


class SessionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        drafts = np.zeros((10, 80, 28, 28), np.uint8)
        for animal, i in np.ndindex(10, 80):
            drafts[animal, i, animal, 0] = 1
            drafts[animal, i, 10+i//28, i%28] = 1
        cls.drafts = drafts
        cls.repaired = np.tile(drafts, (2, 2, 1, 1, 1, 1))
        for rule, step in np.ndindex(2, 2):
            cls.repaired[rule, step, :, :, 16+2*rule+step, 0] = 1
        cls.features = audit152.extract(drafts, cls.repaired, drafts[:, :2], drafts[:, 2:3],
                                        FixtureJudge())

    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.folder = Path(root.name)/"study"
        self.key = study.plan(80, Random(152))
        self.create(self.folder, self.key)
        self.app = study.Session(self.folder)

    def create(self, folder, key):
        study.create(folder, key, self.drafts, self.repaired, self.features, {"test": True})

    def answer_to(self, stop):
        current = self.app.state()
        for row in self.key[current["completed"]:stop]:
            y = row["animal"]
            answer = y if row["source"] == "surrounding" or y < 5 else -1
            current = self.app.answer(current["id"], answer)
        return current

    def test_distinct_indices_correct_arm_and_anonymous_render(self):
        deck = session151._read(self.folder/"deck.json")
        self.assertEqual(len(deck["cards"]), 140)
        self.assertEqual(len({c["id"] for c in deck["cards"]}), 140)
        for y in range(10):
            rows = [r for r in self.key if r["animal"] == y]
            self.assertEqual(Counter(r["source"] for r in rows), dict(draft=7, surrounding=7))
            self.assertEqual(len({r["index"] for r in rows}), 14)
        for card, row in zip(deck["cards"], self.key, strict=True):
            self.assertEqual(set(card), {"id", "image"})
            pool = self.drafts if row["source"] == "draft" else self.repaired[0, 1]
            expected = pool[row["animal"], row["index"]]
            with Image.open(BytesIO(b64decode(card["image"], validate=True))) as im:
                np.testing.assert_array_equal(np.asarray(im), 255*(1-expected))

    def test_reject_twin_bad_source_overwrite_or_mixed_studies(self):
        with self.assertRaises(ValueError):
            study.plan(13)
        with self.assertRaises(FileExistsError):
            self.create(self.folder, self.key)
        with self.assertRaises(ValueError):
            session151.Session(self.folder)
        with self.assertRaises(ValueError):
            self.create(self.folder/"bad", [dict(self.key[0], source="earlier")]+self.key[1:])
        rows = [r for r in self.key if r["animal"] == 0]
        draft = next(r for r in rows if r["source"] == "draft")
        revised = next(r for r in rows if r["source"] == "surrounding")
        revised["index"] = draft["index"]
        with self.assertRaises(ValueError):
            self.create(self.folder/"bad", self.key)

    def test_private_through_card_139_then_lock_and_score(self):
        with patch.object(study, "_audit", side_effect=AssertionError):
            hundred = self.answer_to(100)
            self.assertEqual(set(hundred), {"completed", "locked", "id", "image"})
            self.assertFalse(hundred["locked"])
            self.app = study.Session(self.folder)
            self.assertEqual(self.app.state(), hundred)
            last = self.answer_to(139)
            self.assertEqual(self.app.status(), dict(completed=139, locked=False))
            self.assertEqual(set(last), set(hundred))
            key = self.folder/"key.json"
            key.rename(self.folder/"withheld.json")
            with self.assertRaisesRegex(ValueError, "140"):
                study.score(self.folder)
            self.assertFalse((self.folder/"summary.json").exists())
            (self.folder/"withheld.json").rename(key)
        end = self.answer_to(140)
        self.assertEqual(set(end), {"completed", "locked", "scores", "primary"})
        self.assertTrue(end["locked"])
        self.assertEqual(end["scores"]["draft"], dict(correct=35, total=70, unknown=35))
        self.assertEqual(end["scores"]["surrounding"], dict(correct=70, total=70, unknown=0))
        self.assertEqual(end["primary"]["gap_pp"], 50)
        data = session151._read(self.folder/"summary.json")
        self.assertEqual(data, study.score(self.folder))
        sources = data["rating"]["by_source"]
        self.assertEqual(sources["draft"]["judge"]["correct"], 70)
        self.assertEqual(sources["surrounding"]["judge"]["abstentions"], 70)
        self.assertEqual(data["automatic"]["sources"]["surrounding"]["rejected"], 800)
        encoded = json.dumps(data, allow_nan=False)
        for private in (last["id"], '"responses"', '"features"', '"index"', '"image"', '"labels"'):
            self.assertNotIn(private, encoded)
        with patch.object(study, "_audit", side_effect=AssertionError):
            self.assertEqual(self.app.status(), dict(completed=140, locked=True))
        with self.assertRaises(RuntimeError):
            self.app.answer(last["id"], 9)
        state = session151._read(self.folder/"answers.json")
        state["responses"][0]["label"] = (state["responses"][0]["label"]+1) % 10
        session151._save(self.folder/"answers.json", state)
        with self.assertRaises(ValueError):
            study.score(self.folder)

    def test_same_loopback_protocol_separate_study(self):
        self.assertIn(b"100 sketches", rate151.page())
        self.assertNotIn(b"Revised drawings", rate151.page())
        with rate152.make_server(self.folder, 0) as server:
            self.assertEqual(server.server_address[0], "127.0.0.1")
            thread = Thread(target=server.serve_forever, kwargs={"poll_interval": .02}, daemon=True)
            thread.start()
            conn = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            try:
                conn.request("GET", "/")
                page = conn.getresponse().read()
                self.assertEqual(page, rate152.page())
                for value in (b"Study 152", b"140 sketches", b"Results after card 140", b"14 minutes"):
                    self.assertIn(value, page)
                for value in (b"Human sketches", b"map comparison", b"key.json", b"$total"):
                    self.assertNotIn(value, page)
                for name in ("key", "deck", "answers", "summary"):
                    conn.request("GET", "/"+name+".json")
                    response = conn.getresponse()
                    self.assertEqual(response.status, 404)
                    response.read()
                conn.request("GET", "/state")
                card = json.loads(conn.getresponse().read())
                self.assertEqual(set(card), {"completed", "locked", "id", "image"})
                body = json.dumps(dict(id=card["id"], label=-1))
                headers = {"Content-Type": "application/json"}
                for expected in (403, 200, 409):
                    conn.request("POST", "/answer", body, headers)
                    response = conn.getresponse()
                    self.assertEqual(response.status, expected)
                    response.read()
                    headers["Origin"] = f"http://127.0.0.1:{server.server_port}"
                self.assertEqual(self.app.status(), dict(completed=1, locked=False))
            finally:
                conn.close()
                server.shutdown()
                thread.join(timeout=5)
