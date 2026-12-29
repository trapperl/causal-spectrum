"""CPU-only wiring tests. Stubs exercise the data boundary, not model quality."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

if __package__:
    from . import teacher
else:
    import teacher


class Stub:
    calls = []

    def __init__(self, path):
        pass

    def answers(self, rows):
        Stub.calls.append([r[0] for r in rows])
        return [dict(a="Ivy", b="-", c="!")[r[0]] for r in rows]

    def codes(self, words):
        for i in range(len(words)):
            yield f"{i:064x}"

    def peaks(self):
        return dict(peak_allocated_bytes=0, peak_reserved_bytes=0)


class TestTeacher(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=".")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.args = SimpleNamespace(input=root/"in.tsv", out=root/"out", model=root/"model",
                                    limit=2, batch=2)
        self.args.out.mkdir()
        self.args.model.mkdir()
        (self.args.model/"weights.safetensors").write_bytes(b"stub")
        self.args.input.write_text("a\tIvy sees Ivy.\tWho?\nb\tShe sits.\tWhy?\n"
                                   "c\tSecret.\tHow?\n", encoding="utf-8")
        self.file = self.args.out / "answers.tsv"
        self.codes = self.args.out / "codes.tsv"
        self.log = self.args.out / "teacher.json"
        Stub.calls.clear()
        pin = patch.object(teacher, "version", return_value="4.57.3")
        pin.start()
        self.addCleanup(pin.stop)

    def test_input_boundary(self):
        for invalid in ("x\tWho?\tA\tgold", "x\tX\t?\nx\tY\t?", "x\t\t?", "x\ta  b\t?"):
            self.args.input.write_text(invalid, encoding="utf-8")
            with self.assertRaises(ValueError):
                teacher.run(self.args, Stub)
            self.assertFalse(self.file.exists())

    def test_extraction(self):
        p = "Shiny steel and a blue wheel."
        self.assertEqual(teacher.extract(p, ' “blue  wheel” '), "blue wheel")
        self.assertEqual(teacher.extract(p, ' - '), "-")
        for bad in ("Blue wheel", "wheel is blue", "", "heel", "in", "steel and a red"):
            self.assertEqual(teacher.extract(p, bad), "!")
        tok = SimpleNamespace(decode=lambda tokens, **kw: "".join(map(chr, tokens)))
        tokens = list(map(ord, "steel"))
        self.assertEqual(teacher.decode(tok, p, tokens, {0}), "!")
        self.assertEqual(teacher.decode(tok, p, tokens + [0, 0], {0}), "steel")

    def test_words(self):
        rows = [["id", "L'été, (Ña) L'été... ! xy-z «Hello»", "A" * 97]]
        self.assertEqual(teacher.vocabulary(rows), ["l'été", "xy-z", "«hello»", "Ña"])

    def test_prompt_order_and_budget(self):
        model = teacher.Teacher.__new__(teacher.Teacher)
        model.t, model.tok, model.model, model.stop = MagicMock(), MagicMock(), MagicMock(), {9}
        model.tok.apply_chat_template.side_effect = [[2], [3] * 1025, [2, 3]]
        batch = model.tok.pad.return_value.to.return_value
        batch.input_ids.shape = (2, 2)
        output = model.model.generate.return_value
        output.__getitem__.return_value.tolist.return_value = [[1, 9], [2, 9]]
        model.tok.decode.side_effect = ["Ivy", "Leo"]
        rows = [["a", "Ivy ran.", "Who?"], ["b", "Skipped.", "Who?"], ["c", "Leo ran.", "Who?"]]
        self.assertEqual(model.answers(rows), ["Ivy", "!", "Leo"])
        self.assertFalse(model.tok.apply_chat_template.call_args.kwargs["enable_thinking"])
        self.assertFalse(model.model.generate.call_args.kwargs["do_sample"])
        self.assertEqual(model.model.generate.call_args.kwargs["max_new_tokens"], 24)
        output.__getitem__.assert_called_once_with((slice(None), slice(2, None)))

    def test_resume(self):
        s = teacher.run(self.args, Stub)
        self.assertEqual((s["rows"], s["total"], s["limit"]), (2, 3, 2))
        self.assertNotIn("secret", self.codes.read_text())
        with self.file.open("ab") as f:
            f.write(b"uncommitted\n\xf0")
        self.args.limit = None
        s = teacher.run(self.args, Stub)
        self.assertEqual(Stub.calls, [["a", "b"], ["c"]])
        self.assertEqual([s[k] for k in ("answered", "abstained", "unusable", "generated_rows")],
                         [1, 1, 1, 1])
        self.assertEqual(self.file.read_text().splitlines(),
                         ["a\tIvy sees Ivy.\tWho?\tIvy", "b\tShe sits.\tWhy?\t-",
                          "c\tSecret.\tHow?\t!"])
        self.assertIn("secret", self.codes.read_text())
        self.assertEqual(s["answers_sha256"], teacher.digest(self.file))
        self.assertEqual(s["codes_sha256"], teacher.digest(self.codes))
        self.assertEqual(json.loads(self.log.read_text()), s)
        self.assertEqual(s["status"], "complete")
        self.file.write_bytes(self.file.read_bytes().replace(b"\tIvy\n", b"\tIve\n"))
        with self.assertRaisesRegex(ValueError, "changed"):
            teacher.run(self.args, Stub)

    def test_resume_identity(self):
        teacher.run(self.args, Stub)
        for p in (self.args.input, self.args.model / "weights.safetensors"):
            content = p.read_bytes()
            p.write_bytes(content.replace(b"Ivy", b"Liv") if p == self.args.input else b"new")
            with self.assertRaisesRegex(ValueError, "different"):
                teacher.run(self.args, Stub)
            p.write_bytes(content)
        self.args.batch = 1
        with self.assertRaisesRegex(ValueError, "different"):
            teacher.run(self.args, Stub)

    def test_failure_recovery(self):
        class Fails(Stub):
            def answers(self, rows):
                if rows[0][0] == "c":
                    raise RuntimeError("test")
                return super().answers(rows)

        self.args.limit = None
        with self.assertRaisesRegex(RuntimeError, "test"):
            teacher.run(self.args, Fails)
        self.assertEqual(json.loads(self.log.read_text())["status"], "error")
        self.assertFalse(self.codes.exists())
        self.assertEqual(teacher.run(self.args, Stub)["rows"], 3)
        self.assertEqual(Stub.calls, [["a", "b"], ["c"]])


if __name__ == "__main__":
    unittest.main()
