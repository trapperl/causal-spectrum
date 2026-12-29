import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if __package__:
    from . import dataset, qamr
else:
    import dataset
    import qamr


def article(title, passage, *examples):
    return {"title": title, "paragraphs": [{"context": passage, "qas": [
        {"id": qid, "question": question, "is_impossible": not answers,
         "answers": [{"text": a} for a in answers],
         "plausible_answers": [{"text": "NEVER"}]}
        for qid, question, answers in examples]}]}


DEV = [article("Red_Panda", "Red pandas eat bamboo.",
               ("d", "Who eats bamboo?", ["Red pandas", "pandas"]),
               ("u", "How many?", []))]
TRAIN = [
    article("Birds", "Sparrows\teat\nseeds.", ("a", "What \0food?", ["oops", "seeds"]),
            ("dupe", "WHAT FOOD", ["seeds"]), ("b", "Who?", ["Sparrows"])),
    article("Fish", "Tuna like herring.", ("c", "Why?", [])),
    article("red panda", "Different words.", ("x", "Which?", ["words"])),
    article("Leak", "RED PANDAS eat bamboo!", ("y", "How?", [])),
    article("Leak2", "Unrelated.", ("d", "Who?", [])),
    article("Bad", "A! -", ("bad", "What?", ["!", "-"])),
]


class DatasetTest(unittest.TestCase):
    def test_isolation(self):
        inputs, human, held, gold, meta = dataset.split(TRAIN, DEV, 3, (8, 2))
        self.assertEqual([row[:3] for row in human], inputs)
        self.assertEqual(set(inputs), {("a", "Sparrows eat seeds.", "What food?"),
                                       ("b", "Sparrows eat seeds.", "Who?"),
                                       ("c", "Tuna like herring.", "Why?")})
        self.assertIn("c", [row[0] for row in inputs[:2]])  # article-balanced prefix
        self.assertEqual({row[0]: row[3] for row in human},
                         {"a": "seeds", "b": "Sparrows", "c": "-"})
        self.assertEqual([r[0] for r in held], ["d", "u"])
        self.assertEqual(gold["d"]["answers"], ["Red pandas", "pandas"])
        self.assertEqual(gold["u"]["answers"], [])
        self.assertEqual(meta["dropped"], {"dev_id": 1, "dev_article": 1, "duplicate": 1,
                                           "dev_passage": 1, "reserved_or_invalid_answer": 1})
        self.assertEqual(dataset.split(TRAIN, DEV, 2, (8, 2))[0], inputs[:2])

    def test_guardrails(self):
        with self.assertRaisesRegex(ValueError, "training rows"):
            dataset.split(TRAIN, DEV, 2, (9, 2))
        with self.assertRaisesRegex(ValueError, "dev rows"):
            dataset.split(TRAIN, DEV, 2, (8, 3))
        with self.assertRaisesRegex(ValueError, "cannot sample"):
            dataset.split(TRAIN, DEV, 4, (8, 2))
        with self.assertRaisesRegex(ValueError, "duplicate dev"):
            dataset.split(TRAIN, DEV + DEV, 2, (8, 4))

    def test_files(self):
        with TemporaryDirectory() as path:
            root = Path(path)
            train, dev, out = root / "train", root / "dev", root / "data"
            for dest, articles in ((train, TRAIN), (dev, DEV)):
                dest.write_text(json.dumps({"version": "v2.0", "data": articles}))
            metadata = dataset.prepare(train, dev, out, 3, (8, 2))
            self.assertEqual(json.loads((out / "dataset.json").read_bytes()), metadata)
            self.assertEqual(metadata, dataset.prepare(train, dev, out, 3, (8, 2)))
            self.assertEqual(metadata["dev"]["combined_max_words"], 7)
            teacher = (out / "train.tsv").read_text().splitlines()
            self.assertTrue(all(len(line.split("\t")) == 3 for line in teacher))
            self.assertFalse(any("pandas" in line for line in teacher))
            self.assertNotIn("NEVER", (out / "human.tsv").read_text())

    def test_qamr_split(self):
        with TemporaryDirectory() as path:
            raw, out = Path(path) / "train.tsv", Path(path) / "out"
            text = "\n\n".join(
                f"#Wiki1k:wikipedia:{i}:0:0\nBird {i} flies high.\n"
                f"{'Who flies?':50}Bird {i}\tBird\n{'Who flies?':50}Bird\tunknown"
                for i in range(10))
            raw.write_text(text)
            with self.assertRaises(ValueError):
                qamr.build(raw, out)
            with patch.object(qamr, "DIGEST", sha256(raw.read_bytes()).hexdigest()):
                meta = qamr.build(raw, out)
            self.assertEqual(meta["counts"]["duplicate"], 10)
            self.assertEqual(meta["fit"]["rows"], 8)
            self.assertEqual(meta["holdout"]["multiple_references"], 2)
            self.assertEqual(len((out / "localtest.tsv").read_text().splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
