"""Check transfer to questions and targets absent from the QA training labels."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
from dataset import key
from score import normalize, predictions, SCALE, f1, rounded


def lines(path):
    with path.open(encoding="utf8") as f:
        for line in f:
            yield line.rstrip("\n").split("\t")


def audit(data, model, world):
    gold = json.loads((data / "localtest.json").read_bytes())
    cols = ("walk", "v6", "nearest", "flat")
    pred = predictions(data / "controlled.tsv", gold, ("student", "v6", "nearest", "no_walk"))
    questions, answers, passages = set(), set(), set()
    lessons = Path(__file__).resolve().parent.parent / "lessons"
    for path in [data / "fit.tsv", *sorted(lessons.glob("teacher-?.tsv"))]:
        for _, passage, q, a in lines(path):
            questions.add(key(q))
            passages.add(key(passage))
            answers.add(normalize(a))
    cases = list(lines(data / "localtest.tsv"))
    # Exercise the deployed policy through the same public live byte reader.
    script = "".join("ask " + json.dumps(p, ensure_ascii=False) + " " +
                     json.dumps(q, ensure_ascii=False) + "\n" for _, p, q in cases)
    output = subprocess.run([world, "live", model], input=script,
                            capture_output=True, check=True, encoding="utf8").stdout
    stats = {"all": Counter(), "unseen_question_and_targets": Counter()}
    for (i, p, q), line in zip(cases, output.rstrip("\n").split("\n"), strict=True):
        if key(p) in passages:
            raise ValueError("a test sentence occurred in a training lesson")
        deployed, proof, score = line.split("\t")
        if not score.startswith("score="):
            raise ValueError("unexpected output")
        refs = set(map(normalize, gold[i]["answers"])) - {""} or {""}
        for name, counts in stats.items():
            if name != "all" and (key(q) in questions or answers & refs):
                continue
            counts["questions"] += 1
            counts["protected_route"] += " -> " in proof
            for col, value in zip((*cols, "deployed"), (*pred[i], deployed), strict=True):
                raw = normalize(value) if value not in ("-", "UNKNOWN") else ""
                counts[col + "_exact"] += raw in refs
                if col == "deployed":
                    counts["sum_f1"] += max(f1(raw, a) for a in refs)
    for counts in stats.values():
        counts["deployed_f1_ppm"] = rounded(counts.pop("sum_f1"), counts["questions"])
        counts["deployed_em_ppm"] = rounded(counts["deployed_exact"] * SCALE, counts["questions"])
    print(json.dumps(stats, indent=2, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "model", "world"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    audit(args.data, args.model, args.world)
