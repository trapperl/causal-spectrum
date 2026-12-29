"""Prepare the fixed SQuAD v2 reading split. The teacher sees train.tsv only."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata


SEED = 165
OFFICIAL_ROWS = (130319, 11873)
RESERVED = {"-", "!"}  # Student TSV abstention and teacher extraction failure.


def clean(text):
    return " ".join(text.replace("\0", " ").split())


def key(text):
    # Treat different Unicode forms, punctuation and spacing as possible copies.
    return re.sub(r"[\W_]", "", unicodedata.normalize("NFKC", text).casefold())


def priority(name):
    return sha256(f"{SEED}\0{name}".encode()).digest()


def read_source(path):
    data = path.read_bytes()
    document = json.loads(data)
    if document.get("version") not in ("v2.0", "2.0"):
        raise ValueError(f"expected SQuAD v2 in {path.name}")
    return document["data"], {"sha256": sha256(data).hexdigest(), "bytes": len(data)}


def rows(articles):
    for article in articles:
        title = clean(article["title"])
        for para in article["paragraphs"]:
            context = clean(para["context"])
            context_key = key(context)
            for qa in para["qas"]:
                qid = qa["id"]
                question = clean(qa["question"])
                if not qid or clean(qid) != qid or " " in qid or not title or not context or not question:
                    raise ValueError(f"invalid SQuAD fields at {qid!r}")
                # 'plausible_answers' on a negative must never become a target.
                refs = [clean(a["text"]) for a in qa["answers"]]
                if qa["is_impossible"] != (not refs):
                    raise ValueError(f"inconsistent answerability at {qid}")
                yield title, context_key, (qid, context, question), refs


def sizes(examples):
    result = {"rows": len(examples)}
    for name, fields in (("passage", [1]), ("question", [2]), ("combined", [1, 2])):
        result[name + "_max_bytes"] = max(
            len(" ".join(row[i] for i in fields).encode()) for row in examples)
        result[name + "_max_words"] = max(
            sum(len(row[i].split()) for i in fields) for row in examples)
    return result


def split(train, dev, count, expected=OFFICIAL_ROWS):
    dev_titles, dev_contexts, dev_inputs, gold = set(), set(), [], {}
    for title, ck, row, refs in rows(dev):
        qid = row[0]
        if qid in gold:
            raise ValueError(f"duplicate dev id {qid}")
        dev_titles.add(key(title))
        dev_contexts.add(ck)
        dev_inputs.append(row)
        gold[qid] = {"article": title, "answers": refs}
    if len(dev_inputs) != expected[1]:
        raise ValueError(f"expected {expected[1]} dev rows, got {len(dev_inputs)}")

    groups = defaultdict(list)
    seen_ids, seen_pairs, dropped = set(), set(), Counter()
    total = 0
    for title, ck, row, refs in rows(train):
        total += 1
        qid, context, question = row
        pair = (ck, key(question))
        if qid in gold:
            dropped["dev_id"] += 1
        elif key(title) in dev_titles:
            dropped["dev_article"] += 1
        elif ck in dev_contexts:  # Also excludes every dev (passage, question).
            dropped["dev_passage"] += 1
        elif qid in seen_ids or pair in seen_pairs:
            dropped["duplicate"] += 1
        else:
            # Only enforce a representable target for the paired human control.
            answer = next((a for a in refs if a and a not in RESERVED and a in context), None)
            if refs and answer is None:
                dropped["reserved_or_invalid_answer"] += 1
                continue
            seen_ids.add(qid)
            seen_pairs.add(pair)
            groups[title].append((*row, answer if refs else "-"))
    if total != expected[0]:
        raise ValueError(f"expected {expected[0]} training rows, got {total}")
    if not 0 < count <= len(seen_ids):
        raise ValueError(f"cannot sample {count} from {len(seen_ids)} eligible training rows")

    # One example per available article per pass, with hash-sorted examples
    # inside each article. No stratification on answerability or answer text.
    ranked = []
    for title, group in groups.items():
        order = priority(title)
        for rank, row in enumerate(sorted(group, key=lambda r: priority(r[0]))):
            ranked.append((rank, order, title, row))
    sample = sorted(ranked)[:count]
    human = [t[3] for t in sample]
    inputs = [row[:3] for row in human]
    meta = {
        "seed": SEED, "eligible": len(seen_ids), "dropped": dict(dropped),
        "train": {**sizes(inputs), "articles": len({t[2] for t in sample}),
                  "unanswerable": sum(row[3] == "-" for row in human)},
        "dev": {**sizes(dev_inputs), "articles": len({r["article"] for r in gold.values()}),
                "unanswerable": sum(not r["answers"] for r in gold.values()),
                "reserved_literal_refs": sum(a in RESERVED for r in gold.values() for a in r["answers"])},
    }
    return inputs, human, dev_inputs, gold, meta


def write(path, text):
    packed = text.encode()
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(packed)
    temp.replace(path)
    return {"bytes": len(packed), "sha256": sha256(packed).hexdigest()}


def prepare(train_path, dev_path, out, count, expected=OFFICIAL_ROWS):
    train, train_meta = read_source(train_path)
    dev, dev_meta = read_source(dev_path)
    inputs, human, held, gold, meta = split(train, dev, count, expected)
    out.mkdir(parents=True, exist_ok=True)
    meta["sources"] = {"train": {**train_meta, "rows": expected[0]},
                       "dev": {**dev_meta, "rows": expected[1]}}
    files = meta["outputs"] = {}
    for name, records in (("train.tsv", inputs), ("human.tsv", human), ("dev.tsv", held)):
        files[name] = write(out / name, "".join("\t".join(r) + "\n" for r in records))
    files["dev.json"] = write(out / "dev.json", json.dumps(gold, ensure_ascii=False) + "\n")
    write(out / "dataset.json", json.dumps(meta, indent=2, sort_keys=True) + "\n")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("--train", "--dev", "--out"):
        parser.add_argument(arg, required=True, type=Path)
    parser.add_argument("--count", type=int, default=32768)
    args = parser.parse_args()
    print(json.dumps(prepare(args.train, args.dev, args.out, args.count), sort_keys=True))
