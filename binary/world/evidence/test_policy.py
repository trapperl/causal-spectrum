"""Protocol fixtures. Only manufactured strings, fake traces and temporary files."""
import copy
import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from run import forecast
import legacy
import policy
import pool
from common import FOLDS, digest, hashes, sufficient, write

M = 1_000_000


class PolicyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=os.getenv("TMPDIR") or Path.cwd())
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)

    def test_split_without_labels(self):
        def item(i, name, passage, question="Why?"):
            return name, pool.key(passage), (str(i), passage, question)

        # The old row sorts first by the same 165 sampling key used by folds().
        title = min((f"A{i}" for i in range(100)), key=pool.priority)
        old = item(1, title, "touched")
        untouched = [item(10+i, f"A{i}", f"new {i}") for i in range(100)]
        if pool.priority(untouched[int(title[1:])][2][0]) < pool.priority("1"):
            old = item(untouched[int(title[1:])][2][0], title, "touched")
            untouched[int(title[1:])] = item(1, title, "kept")
        dev = [item(500, "dev", "held")]
        # A single extra row in another title would change the sample priority.
        other = next(t for t in ("A0", "A1") if t != title)
        third = next(t for t in ("A2", "A3") if t != title)
        train = [old, *untouched, item(501, other, "TOU_ched!!", "different"),
                 item(502, other, "other"), item(503, third, "OTher!", "else"),
                 item(504, "DEV", "no"), item(505, other, "HeLd"), item(500, other, "id only"),
                 item(506, untouched[0][0], untouched[0][2][1], "WHY")]
        parts, _ = pool.folds(train, dev, [old[2]])
        self.assertEqual([len(parts[n]) for n in FOLDS], [40, 20, 20, 20])
        self.assertEqual({r[2] for n in FOLDS for r in parts[n]}, {r[2] for r in untouched})
        titles = sorted({row[0].lower() for row in untouched},
                        key=lambda t: hashlib.sha256(b"166\0"+t.encode()).digest())
        self.assertEqual({r[0] for r in parts["fresh"]}, {t for i, t in enumerate(titles) if i%10 >= 8})
        with self.assertRaises(ValueError):
            pool.folds(train, dev, [untouched[-1][2]])
        # Structural inventory must also accept a label-free view.
        articles = [dict(title="T", paragraphs=[dict(context="x", qas=[dict(id="a", question="y")])])]
        self.assertEqual(list(pool.inventory(articles)), [item("a", "T", "x", "y")])

    def test_actual_branch_and_removal(self):
        records = [dict(id=str(i), raw=raw, emitted=e, rendered=rendered)
                   for i, (raw, e, rendered) in enumerate([
                       ("UNKNOWN", 1, "-"), ("the", 1, "the"), ("lost", 0, "-"),
                       ("Éva", 1, "Éva"), ("-", 1, "-")])]
        before = copy.deepcopy(records)
        counts = [policy.account(r, ("a", [])) for r in records]
        self.assertEqual([r["collision"] for r in counts], [1, 0, 0, 0, 1])
        self.assertEqual([r["g"] for r in counts], [0, 0, 0, M, 0])
        self.assertEqual(policy.release(records[0]), [1, "UNKNOWN"])
        self.assertEqual(policy.release(records[0], True), [0, "UNKNOWN"])
        row = policy.account(records[1], ("a", ["the"]))
        self.assertEqual((row["h"], row["xloss"], row["f0"]), (M, M, M))
        row = policy.account(records[3], ("a", ["the", "Éva Blue", "Éva"]))
        self.assertEqual((row["h"], row["xloss"], row["f0"]), (M, M, 0))
        self.assertEqual(policy.account(records[3], ("a", ["Éva Blue"]))["h"], 666667)
        scores = [dict(score=n, status="OK" if n else "NO_SUPPORT") for n in (0, 0, 11, 1)]
        cuts = dict(strict=11, budgeted=11)
        result = policy.decisions(records, scores, cuts)
        self.assertEqual(result[3][-1], dict(strict=[1, "Éva"], budgeted=[0, "UNKNOWN"]))
        policy.verify_actions(records, result, cuts)
        self.assertEqual(records, before)
        self.assertEqual([policy.release(r) for r in records], [r[1] for r in result])
        result[2][-1]["strict"] = [1, "lost"]
        with self.assertRaises(ValueError):
            policy.verify_actions(records, result, cuts)

    def test_trace_bytes_and_lock(self):
        out = self.out
        (out / "dev.tsv").write_text("z\t(Éva).\tWho?\n")
        (out / "dev.trace").write_text(
            "z\t1\tÉva\tÉva\t1\t5\t100\t99\t65536\t" + (bytes(16)+b"\xff"+bytes(23)).hex()+"\n")
        write(out / "replay.json", {"student_column": hashlib.sha256("z\tÉva\n".encode()).hexdigest()})
        self.assertEqual(policy.observations(out, "dev")[0]["raw"], "Éva")
        write(out / "lock.json", {"files": hashes(out, ["dev.trace"]), "source": {}})
        lock = digest(out / "lock.json")
        policy.checked_lock(out, lock)
        (out / "dev.trace").write_text((out / "dev.trace").read_text().replace("\t5\t", "\t4\t"))
        with self.assertRaises(ValueError):
            policy.observations(out, "dev")
        with self.assertRaises(ValueError):
            policy.checked_lock(out, lock)

    def test_cache_replay_requires_all_rows(self):
        out = self.out
        (out / "data").mkdir()
        (out / "data/dev.tsv").write_text("q\tp\tq\n")
        (out / "predictions.tsv").write_text(
            "id\tstudent\tsurface\thuman\tno_walk\tv6\tnearest\nq\tv\tv\tv\tv\tv\tv\n")
        with patch.object(legacy, "JOB", out), patch.object(legacy.subprocess, "check_output",
                                                             return_value=b"q\tv\n"):
            with self.assertRaises(ValueError):
                legacy.replay(out)

    def test_stops(self):
        ok = dict(articles=20, answerable=500, unsupported=250, K=100)
        self.assertTrue(sufficient(ok))
        for key in ok:
            self.assertFalse(sufficient({**ok, key: ok[key]-1}))
        self.assertTrue(forecast(60000, 1100, 45000)["permitted"])
        self.assertFalse(forecast(60000, 10000, 45000)["permitted"])

    def test_reconcile_rendered_refusal(self):
        row = dict(questions=1, refusals=0, em=M, f1=M)
        baseline = dict(unsupported=row, answerable=row, all=dict(row, questions=2))
        rows = [dict(u=1, collision=1), dict(u=0, collision=0)]
        ref = {k: dict(em=M, f1=M, abstain=n) for k, n in
               [("answerable", 0), ("unanswerable", M), ("all", M // 2)]}
        policy.verify_baseline(baseline, rows, ref)
        ref["all"]["f1"] -= 1
        with self.assertRaises(ValueError):
            policy.verify_baseline(baseline, rows, ref)


if __name__ == "__main__":
    unittest.main()
