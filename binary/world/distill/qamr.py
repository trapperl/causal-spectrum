"""Build a fixed article split from the QAMR readable training file only."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from .dataset import SEED, RESERVED, clean, key, priority, sizes, write
else:
    from dataset import SEED, RESERVED, clean, key, priority, sizes, write


SOURCE = ("https://raw.githubusercontent.com/uwnlp/qamr/"
          "956b0eb2d5857f4aafa1af257ba06fa6cb683b99/data/readable/train.tsv")
DIGEST = "6e0fcc7906062c077648b714958641994e1161b1bf50274103c408e0ad25568d"
NOTICE = """MIT License

Copyright (c) 2017 Julian Michael

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def records(text):
    for block in text.strip().split("\n\n"):
        name, sentence, *lines = block.split("\n")
        sentence = clean(sentence)
        prefix, site, page, _, _ = name[1:].split(":")
        if prefix != "Wiki1k" or site not in ("wikipedia", "wikinews") or not page.isdigit():
            raise ValueError(f"unexpected QAMR identifier {name}")
        for n, line in enumerate(lines):
            # The readable format pads the question to 50 characters.
            row = (f"{name[1:]}:{n}", sentence, clean(line[:50]))
            answers = [clean(a) for a in line[50:].split("\t")]
            refs = [a for a in answers if a and a not in RESERVED and a in sentence]
            yield f"{prefix}:{site}:{page}", row, refs


def build(source, out):
    data = source.read_bytes()
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError(f"expected exact bytes from {SOURCE}")
    counts = Counter()
    pairs = {}
    articles = {}
    for article, row, refs in records(data.decode()):
        counts["source_questions"] += 1
        qid, context, question = row
        if not question.endswith("?") or not refs:
            counts["no_span_or_question"] += 1
            continue
        _, site, page = article.split(":")
        articles[article] = f"https://en.{site}.org/?curid={page}"
        pair = (context, question)
        if pair in pairs:
            counts["duplicate"] += 1
        else:
            pairs[pair] = (article, row, [])
        stored = pairs[pair][2]
        stored.extend(answer for answer in refs if answer not in stored)

    # Keep all rows of the same source article on one side. Withhold the
    # first fifth of articles in a stable hash order, without answer stratification.
    held = set(sorted(articles, key=priority)[:len(articles) // 5])
    held_contexts = {key(row[1]) for article, row, _ in pairs.values() if article in held}
    all_rows, fit, inputs, gold = [], [], [], {}
    fit_articles, ids, seen = set(), set(), set()
    for article, row, refs in pairs.values():
        qid, context, question = row
        if qid in ids:
            raise ValueError("duplicate QAMR id")
        ids.add(qid)
        all_rows.append((*row, refs[0]))
        normalized = (key(context), key(question))
        if article not in held and normalized[0] in held_contexts:
            counts["held_sentence_in_fit"] += 1
        elif normalized in seen:
            counts["normalized_duplicate"] += 1
        else:
            seen.add(normalized)
            if article in held:
                inputs.append(row)
                gold[qid] = {"article": article, "answers": refs}
            else:
                fit_articles.add(article)
                fit.append((*row, refs[0]))
    if fit_articles & held or {key(r[1]) for r in fit} & held_contexts:
        raise ValueError("split overlap")
    metadata = {
        "source": SOURCE, "raw_sha256": DIGEST, "split": "train", "seed": SEED,
        "annotation": "Michael et al., Crowdsourcing Question-Answer Meaning Representations, "
                      "NAACL 2018, https://aclanthology.org/N18-2089/. Human annotations.",
        "repository_license": NOTICE,
        "text_credits": "Wikipedia contributors, CC BY-SA 3.0 at collection "
                        "(https://creativecommons.org/licenses/by-sa/3.0/). "
                        "Wikinews contributors, CC BY 2.5 at collection "
                        "(https://creativecommons.org/licenses/by/2.5/) or public domain "
                        "for articles before September 25, 2005. See article links.",
        "processing": "Whitespace normalized. Require a question ending in '?' and a literal "
                      "answer. Group repeated sentence-question pairs. Use the first valid "
                      "answer for fitting and all valid references for scoring. Withhold the "
                      "first fifth of article IDs in seeded SHA-256 order. Remove shared "
                      "sentences from fit and normalized duplicate pairs from each side.",
        "counts": dict(counts), "all": sizes(all_rows),
        "fit": {**sizes(fit), "articles": len(fit_articles)},
        "holdout": {**sizes(inputs), "articles": len({q['article'] for q in gold.values()}),
                    "multiple_references": sum(len(q["answers"]) > 1 for q in gold.values())},
        "articles": articles,
    }
    out.mkdir(exist_ok=True, parents=True)
    files = metadata["outputs"] = {}
    for name, rows in (("local.tsv", all_rows), ("fit.tsv", fit), ("localtest.tsv", inputs)):
        files[name] = write(out / name, "".join("\t".join(row) + "\n" for row in rows))
    files["localtest.json"] = write(out / "localtest.json", json.dumps(gold, ensure_ascii=False) + "\n")
    write(out / "local.provenance.json", json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return {k: metadata[k] for k in ("counts", "fit", "holdout", "outputs")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.train, args.out), indent=2))
