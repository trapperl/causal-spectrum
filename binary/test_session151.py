"""Offline session checks with generated binary fixtures and a tiny fake judge."""

import base64
from collections import Counter
from http.client import HTTPConnection
from io import BytesIO
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from threading import Thread
import unittest

import numpy as np
from PIL import Image

from binary import audit151, rate151, session151 as study


class FixtureJudge:
    def predict(self, images):
        labels = images[:, :10, 0].argmax(axis=1)
        labels[images[:, 15].any(axis=1)] = -1
        return labels


def fixture(count, y):
    pages = np.zeros((10, count, 28, 28), np.uint8)
    for animal, i in np.ndindex(10, count):
        pages[animal, i, animal, 0] = 1
        pages[animal, i, y, i:i+4] = 1
    return pages


class SessionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.images = np.stack([fixture(8, y) for y in (12, 15, 18)])
        cls.humans = fixture(3, 21)
        cls.features = audit151.extract(cls.images, cls.humans, cls.images[0],
                                        fixture(4, 24), FixtureJudge())

    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.folder = Path(root.name)/"study"
        self.plan = study.plan(8, Random(151))
        study.create(self.folder, self.plan, self.images, self.humans, self.features, {"test": True})
        self.app = study.Session(self.folder)

    def read(self, name):
        return json.loads((self.folder/name).read_text(encoding="utf-8"))

    def answer_to(self, stop):
        current = self.app.state()
        for row in self.plan[current["completed"]:stop]:
            y = row["animal"]
            answer = y if row["source"] == "human" or (row["source"] == "original" and y < 5) else -1
            current = self.app.answer(current["id"], answer)
        return current

    def test_deck_balance_and_disjoint_draw_indices(self):
        with self.assertRaises(ValueError):
            study.plan(6)
        for attempts in (7, 8, 80):
            plan = study.plan(attempts, Random(90))
            self.assertEqual(len(plan), 100)
            for animal in range(10):
                cards = [r for r in plan if r["animal"] == animal]
                self.assertEqual(Counter(r["source"] for r in cards), dict(original=4, human=3, map=3))
                generated = [r["index"] for r in cards if r["source"] != "human"]
                self.assertEqual(len(set(generated)), 7)
                self.assertTrue(all(0 <= i < attempts for i in generated))
                self.assertEqual(sorted(r["index"] for r in cards if r["source"] == "human"), [0, 1, 2])

    def test_separate_private_key_anonymous_deck_and_responses(self):
        deck, key = self.read("deck.json"), self.read("key.json")
        self.assertEqual(len({c["id"] for c in deck["cards"]}), 100)
        pools = dict(original=self.images[0], map=self.images[1], human=self.humans)
        for card, row in zip(deck["cards"], key["cards"], strict=True):
            self.assertEqual(set(card), {"id", "image"})
            self.assertEqual(card["id"], row["id"])
            png = base64.b64decode(card["image"], validate=True)
            with Image.open(BytesIO(png)) as im:
                self.assertEqual(im.format, "PNG")
                expected = pools[row["source"]][row["animal"], row["index"]]
                np.testing.assert_array_equal(np.asarray(im), 255*(1-expected))
        self.answer_to(2)
        state = self.read("answers.json")
        self.assertEqual(set(state), {"session", "responses", "locked"})
        self.assertTrue(all(set(x) == {"label", "id"} for x in state["responses"]))
        self.assertEqual(self.read("key.json"), key)
        self.assertNotIn("responses", key)
        with self.assertRaises(FileExistsError):
            study.create(self.folder, self.plan, self.images, self.humans, self.features, {})

    def test_resumes_same_anonymous_card_and_rejects_stale_answers(self):
        first = self.app.state()
        self.assertEqual(set(first), {"id", "image", "locked", "completed"})
        second = self.app.answer(first["id"], -1)
        self.assertNotEqual(second["id"], first["id"])
        other = study.Session(self.folder)
        self.assertEqual(other.state(), second)
        for ident in (first["id"], self.read("deck.json")["cards"][2]["id"]):
            with self.assertRaises(RuntimeError):
                other.answer(ident, 0)
        for invalid in (True, None, "1", -2, 10, 1.0):
            with self.assertRaises(ValueError):
                other.answer(second["id"], invalid)
        self.assertEqual(self.app.state(), second)
        self.assertEqual(set(second), set(first))
        self.assertFalse(second["locked"])
        self.assertEqual(second["completed"], 1)

    def test_no_scores_until_last_response_then_aggregate_only(self):
        last = self.answer_to(99)
        self.assertEqual(last["completed"], 99)
        self.assertEqual(set(last), {"id", "image", "locked", "completed"})
        with self.assertRaises(ValueError):
            study.score(self.folder)
        self.assertFalse((self.folder/"summary.json").exists())
        end = self.answer_to(100)
        self.assertTrue(end["locked"])
        self.assertEqual(end["scores"]["original"], dict(correct=20, total=40, unknown=20))
        self.assertEqual(end["scores"]["human"]["correct"], 30)
        self.assertEqual(end["scores"]["map"]["unknown"], 30)
        self.assertEqual(end["primary"]["gap_pp"], -50)
        report = self.read("summary.json")
        self.assertEqual(study.score(self.folder), report)
        self.assertEqual(report["rating"]["by_source"]["original"]["owner"]["clean_correct"], 0)
        self.assertEqual(report["rating"]["by_source"]["original"]["judge"]["correct"], 40)
        auto = report["automatic"]["sources"]
        self.assertEqual(auto["original"]["right"], 80)
        self.assertEqual(auto["original"]["penalized_right"], 0)
        self.assertEqual(auto["map"]["rejected"], 80)
        self.assertEqual(auto["human"]["right"], 30)
        encoded = json.dumps(report, allow_nan=False)
        for private in (last["id"], '"responses"', '"features"', '"index"', '"image"'):
            self.assertNotIn(private, encoded)
        resumed = study.Session(self.folder)
        self.assertEqual(resumed.state(), end)
        with self.assertRaises(RuntimeError):
            resumed.answer(last["id"], 9)
        self.assertEqual(resumed.state(), end)

    def test_order_and_lock_changes_rejected(self):
        self.answer_to(100)
        (self.folder/"summary.json").unlink()
        for name in ("key.json", "deck.json", "answers.json"):
            path = self.folder/name
            original = path.read_bytes()
            data = self.read(name)
            rows = data["responses" if name == "answers.json" else "cards"]
            rows[0], rows[1] = rows[1], rows[0]
            study._save(path, data)
            with self.assertRaises(ValueError):
                study.score(self.folder)
            path.write_bytes(original)
        key = self.read("key.json")
        key["session"] = "other"
        study._save(self.folder/"key.json", key)
        with self.assertRaises(ValueError):
            study.score(self.folder)
        self.assertFalse((self.folder/"summary.json").exists())

    def test_changed_labels_and_images_rejected_after_lock(self):
        self.answer_to(100)
        for name in ("answers.json", "key.json", "deck.json"):
            path = self.folder/name
            original = path.read_bytes()
            data = self.read(name)
            if name == "answers.json":
                row = data["responses"][0]
                row["label"] = (row["label"]+1) % 10
            elif name == "key.json":
                data["cards"][0]["animal"] = (data["cards"][0]["animal"]+1) % 10
            else:
                data["cards"][0]["image"] = "changed"
            study._save(path, data)
            with self.assertRaises(ValueError):
                study.score(self.folder)
            path.write_bytes(original)

    def test_early_lock_and_corrupted_answer_rejected(self):
        self.answer_to(1)
        state = self.read("answers.json")
        state["locked"] = True
        study._save(self.folder/"answers.json", state)
        with self.assertRaises(ValueError):
            study.score(self.folder)
        state["locked"] = False
        state["responses"][0]["label"] = True
        study._save(self.folder/"answers.json", state)
        with self.assertRaises(ValueError):
            study.Session(self.folder)

    def test_local_server_saves_only_one_answer_on_double_submit(self):
        with rate151.make_server(self.folder, port=0) as server:
            self.assertEqual(server.server_address[0], "127.0.0.1")
            thread = Thread(target=server.serve_forever, kwargs={"poll_interval": .02}, daemon=True)
            thread.start()
            conn = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            try:
                conn.request("GET", "/")
                response = conn.getresponse()
                self.assertEqual(response.status, 200)
                self.assertIn(b"Start study", response.read())
                for path in ("/key.json", "/deck.json", "/answers.json", "/summary.json"):
                    conn.request("GET", path)
                    response = conn.getresponse()
                    self.assertEqual(response.status, 404)
                    response.read()
                conn.request("GET", "/state")
                response = conn.getresponse()
                self.assertEqual(response.status, 200)
                self.assertEqual(response.getheader("Cache-Control"), "no-store")
                first = json.loads(response.read())
                self.assertEqual(first, self.app.state())
                body = json.dumps({"id": first["id"], "label": -1})
                headers = {"Content-Type": "application/json",
                           "Origin": f"http://127.0.0.1:{server.server_port}"}
                for expected in (200, 409):
                    conn.request("POST", "/answer", body, headers)
                    response = conn.getresponse()
                    self.assertEqual(response.status, expected)
                    result = json.loads(response.read())
                    if expected == 200:
                        self.assertEqual(result, self.app.state())
                        self.assertEqual(set(result), set(first))
                self.assertEqual(self.app.state()["completed"], 1)
            finally:
                conn.close()
                server.shutdown()
                thread.join(timeout=5)
