import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if __package__:
    from . import score
else:
    import score


GOLD = {"a": {"article": "Birds", "answers": ["the sparrow", "song bird"]},
        "b": {"article": "Birds", "answers": []},
        "c": {"article": "Fish", "answers": ["silvery fish"]},
        "d": {"article": "Fish", "answers": []}}
HEADER = "\t".join(["id", *score.MODELS]) + "\n"
ROWS = ("a\tA song, bird!\t-\tsparrow\t-\tcat\t-\n"
        "b\t-\t-\t-\t-\tcat\t-\n"
        "c\tfish\tfish\tsilvery fish\t-\tcat\t-\n"
        "d\t-\t-\t-\t-\tcat\t-\n")


class ScoreTest(unittest.TestCase):
    def test_standard_normalization(self):
        self.assertEqual(score.normalize("A-bird, the BIRD! An egg."), "abird bird egg")
        self.assertEqual(score.f1("one one one two", "one two"), 666667)
        self.assertEqual(score.f1("", ""), score.SCALE)
        self.assertEqual(score.f1("", "fish"), 0)

    def test_paired(self):
        with TemporaryDirectory() as path:
            a, b, out = [Path(path) / name for name in ("gold", "pred", "report")]
            a.write_text(json.dumps(GOLD))
            b.write_text(HEADER + ROWS)
            report = score.score(a, b, out)
            self.assertEqual(json.loads(out.read_bytes()), report)
            student = report["scores"]["student"]
            self.assertEqual(student["all"], {"em": 750000, "f1": 916667, "abstain": 500000})
            self.assertEqual(student["answerable"]["em"], 500000)
            self.assertEqual(student["unanswerable"]["em"], 1000000)
            self.assertEqual(report["scores"]["nearest"]["all"]["em"], 500000)
            paired = report["student_minus"]
            self.assertEqual(paired["surface"]["answerable"]["em"],
                             {"lo": 0, "delta": 500000, "hi": 1000000})
            self.assertEqual(paired["human"]["all"]["em"]["delta"], -250000)
            self.assertEqual(paired["v6"]["unanswerable"]["em"]["lo"], 1000000)
            self.assertEqual(report["support"]["all"]["articles"], 2)

    def test_complete_predictions_required(self):
        with TemporaryDirectory() as path:
            pred = Path(path) / "pred.tsv"
            for body in ("", HEADER, HEADER + ROWS + ROWS,
                         HEADER + ROWS.replace("a\t", "x\t", 1),
                         HEADER + ROWS.replace("fish", "", 1)):
                pred.write_text(body)
                with self.assertRaises(ValueError):
                    score.predictions(pred, GOLD)

    def test_answerable_only(self):
        with TemporaryDirectory() as path:
            a, b, out = [Path(path) / name for name in ("gold", "pred", "report")]
            a.write_text(json.dumps({"a": GOLD["a"], "c": GOLD["c"]}))
            b.write_text("id\tstudent\tv6\tnearest\na\tsparrow\t-\t-\nc\tfish\t-\t-\n")
            report = score.score(a, b, out, answerable_only=True)
            self.assertEqual(report["scores"]["student"]["all"]["em"], 500000)
            self.assertNotIn("unanswerable", report["support"])
            self.assertEqual(set(report["scores"]), set(score.LOCAL_MODELS))
            with self.assertRaises(ValueError):
                score.score(a, b, out)  # SQuAD requires all six columns
            with self.assertRaisesRegex(ValueError, "negative"):
                score.evaluate(GOLD, {}, answerable_only=True)


if __name__ == "__main__":
    unittest.main()
