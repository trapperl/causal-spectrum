"""Score held-out answers using SQuAD v2 metrics, pairing contrasts by article."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import string


SCALE = 1_000_000
SEED = 165
DRAWS = 2_000
MODELS = ("student", "surface", "human", "no_walk", "v6", "nearest")
LOCAL_MODELS = ("student", "v6", "nearest")
SPLITS = ("all", "answerable", "unanswerable")
PUNCTUATION = str.maketrans("", "", string.punctuation)
ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalize(text):
    text = text.lower().translate(PUNCTUATION)
    return " ".join(ARTICLES.sub(" ", text).split())


def rounded(n, d):
    return (n + d // 2) // d if n >= 0 else -rounded(-n, d)


def f1(prediction, reference):
    left, right = prediction.split(), reference.split()
    if not left or not right:
        return SCALE if left == right else 0
    overlap = sum((Counter(left) & Counter(right)).values())
    return rounded(2 * SCALE * overlap, len(left) + len(right))


def predictions(path, gold, models=MODELS):
    found = {}
    with path.open(encoding="utf-8") as stream:
        if stream.readline().rstrip("\n").split("\t") != ["id", *models]:
            raise ValueError("unexpected prediction columns")
        for line in stream:
            qid, *answers = line.rstrip("\n").split("\t")
            if qid in found or qid not in gold:
                raise ValueError(f"unknown or duplicate prediction id {qid}")
            if len(answers) != len(models) or not all(a.strip() for a in answers):
                raise ValueError(f"missing prediction at {qid} (use '-' to abstain)")
            found[qid] = answers
    if len(found) != len(gold):
        raise ValueError(f"expected {len(gold)} predictions, got {len(found)}")
    return found


def interval(groups, col, draws):
    # Each draw reuses the same articles across models. Keep the question
    # denominator paired too, since articles contain different numbers of rows.
    total = sum(row[0] for row in groups)
    differences = [row[1] - row[col] for row in groups]
    deltas = sorted(rounded(sum(differences[i] for i in sample), n)
                    for sample, n in draws if n)
    if not deltas:
        raise ValueError("no questions in bootstrap")
    trim = len(deltas) // 40
    return {"delta": rounded(sum(differences), total),
            "lo": deltas[trim], "hi": deltas[-trim - 1]}


def evaluate(gold, pred, answerable_only=False, walk_control=False):
    if answerable_only and any(not q["answers"] for q in gold.values()):
        raise ValueError("answerable-only evaluation contains a negative example")
    models = (LOCAL_MODELS + (("no_walk",) if walk_control else ())) if answerable_only else MODELS
    splits = SPLITS[:2] if answerable_only else SPLITS
    titles = sorted({q["article"] for q in gold.values()})
    index = {title: i for i, title in enumerate(titles)}
    # Per metric and split, a row contains [support, sum for each model].
    groups = {split: {metric: [[0] * (len(models) + 1) for _ in titles]
                      for metric in ("em", "f1", "abstain")}
              for split in splits}
    for qid, q in gold.items():
        # Match the reference evaluation's empty-normalized-reference filter.
        refs = set(map(normalize, q["answers"])) - {""} or {""}
        part = "answerable" if q["answers"] else "unanswerable"
        k = index[q["article"]]
        values = []
        for raw in pred[qid]:
            answer = normalize(raw) if raw != "-" else ""
            values.append((SCALE * (answer in refs),
                           max(f1(answer, ref) for ref in refs),
                           SCALE * (raw == "-")))
        for split in ("all", part):
            for metric, scores in zip(("em", "f1", "abstain"), zip(*values)):
                row = groups[split][metric][k]
                row[0] += 1
                for i, value in enumerate(scores, 1):
                    row[i] += value

    rng = random.Random(SEED)
    samples = [[rng.randrange(len(titles)) for _ in titles] for _ in range(DRAWS)]
    scores = {model: {} for model in models}
    paired = {model: {} for model in models[1:]}
    stats = {}
    for split, metrics in groups.items():
        counts = [r[0] for r in metrics["em"]]
        n = sum(counts)
        if not n:
            raise ValueError(f"empty {split} split")
        draws = [(s, sum(counts[i] for i in s)) for s in samples]
        stats[split] = {"questions": n, "articles": sum(bool(c) for c in counts),
                        "valid_draws": sum(bool(size) for _, size in draws)}
        for i, model in enumerate(models, 1):
            scores[model][split] = {
                m: rounded(sum(row[i] for row in table), n) for m, table in metrics.items()}
            if model != "student":
                paired[model][split] = {
                    m: interval(metrics[m], i, draws) for m in ("em", "f1")}
    return {"scale": SCALE, "scores": scores, "student_minus": paired, "support": stats,
            "bootstrap": {"unit": "article", "paired": True, "draws": DRAWS,
                          "seed": SEED, "percentile_interval": 95}}


def score(gold_path, pred_path, out, answerable_only=False, walk_control=False):
    gold = json.loads(gold_path.read_bytes())
    models = (LOCAL_MODELS + (("no_walk",) if walk_control else ())) if answerable_only else MODELS
    report = evaluate(gold, predictions(pred_path, gold, models), answerable_only, walk_control)
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_suffix(out.suffix + ".tmp")
    temp.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    temp.replace(out)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("--gold", "--pred", "--out"):
        parser.add_argument(arg, required=True, type=Path)
    parser.add_argument("--answerable-only", action="store_true",
                        help="QAMR split with only student, v6 and nearest columns")
    parser.add_argument("--walk-control", action="store_true", help="extra no_walk column with --answerable-only")
    args = parser.parse_args()
    if args.walk_control and not args.answerable_only:
        parser.error("use --walk-control with --answerable-only")
    print(json.dumps(score(args.gold, args.pred, args.out, args.answerable_only, args.walk_control), sort_keys=True))
