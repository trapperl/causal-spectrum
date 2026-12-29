"""Rebuild the question inventory. Keep all outcomes outside the split and trace files."""
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import sys

from common import HERE, FOLDS, JOB, OLD, TRAIN, read, require, tsv, write

sys.path.insert(0, str(HERE.parent / "distill"))
from dataset import clean, key, priority, read_source, RESERVED, OFFICIAL_ROWS


def inventory(articles):
    """No answer, answerability or plausible-answer field is read here."""
    for article in articles:
        title = clean(article["title"])
        for par in article["paragraphs"]:
            p = clean(par["context"])
            ck = key(p)
            for entry in par["qas"]:
                qid, q = entry["id"], clean(entry["question"])
                require(title and p and q and qid and clean(qid) == qid and " " not in qid,
                        "bad source")
                yield title, ck, (qid, p, q)


def folds(train, dev, old, invalid=frozenset()):
    """First reproduce 165's ordered sample, then remove every touched passage."""
    titles, passages, ids = set(), set(), set()
    for title, ck, (qid, _, _) in dev:
        require(qid not in ids, "duplicate dev question")
        titles.add(key(title))
        passages.add(ck)
        ids.add(qid)
    origins, groups = defaultdict(set), defaultdict(list)
    seen, pairs, eligible = set(), set(), []
    for title, ck, row in train:
        origins[ck].add(title)
        qid, _, question = row
        tk = key(title)
        pair = ck, key(question)
        if qid in ids or tk in titles or ck in passages or qid in seen or pair in pairs:
            continue
        if qid in invalid:
            continue
        seen.add(qid)
        pairs.add(pair)
        groups[title].append(row)
        eligible.append((tk, ck, row))
    ranked = [(rank, priority(t), t, row) for t, group in groups.items()
              for rank, row in enumerate(sorted(group, key=lambda r: priority(r[0])))]
    require([r[-1] for r in sorted(ranked)[:len(old)]] == old, "165 sample mismatch")
    used = {key(p) for _, p, _ in old}
    old_ids = {qid for qid, _, _ in old}
    require(len(old_ids) == len(old), "repeated old id")
    keep = [(t, ck, row) for t, ck, row in eligible
            if ck not in used and row[0] not in old_ids and len(origins[ck]) == 1]
    order = sorted({t for t, _, _ in keep},
                   key=lambda t: (sha256(b"166\0" + t.encode()).digest(), t))
    allocation = {t: (0 if i % 10 < 4 else (i % 10)//2 - 1) for i, t in enumerate(order)}
    parts = {name: [] for name in FOLDS}
    for title, ck, row in keep:
        parts[FOLDS[allocation[title]]].append((title, ck, row))
    parts["dev"] = [(key(t), ck, row) for t, ck, row in dev]
    sets = {k: ({t for t, _, _ in v}, {ck for _, ck, _ in v}, {r[0] for _, _, r in v})
            for k, v in parts.items()}
    for a, b in combinations(sets.values(), 2):
        require(all(left.isdisjoint(right) for left, right in zip(a, b)), "overlapping folds")
    for name, (_, contexts, questions) in sets.items():
        require(used.isdisjoint(contexts) and old_ids.isdisjoint(questions)
                and len(questions) == len(parts[name]), "old exposure or duplicate")
    return parts, len(eligible)


def invalid_ids(articles):
    # Only the legacy format exclusion, if present. No outcome is stored.
    for article in articles:
        for par in article["paragraphs"]:
            p = clean(par["context"])
            for entry in par["qas"]:
                refs = [clean(a["text"]) for a in entry["answers"]]
                if refs and not any(a and a not in RESERVED and a in p for a in refs):
                    yield entry["id"]


def prepare(out):
    meta = read(JOB / "data/dataset.json")
    train = list(inventory(read_source(TRAIN)[0]))
    dev = list(inventory(read_source(OLD / "input/data/dev-v2.0.json")[0]))
    require((len(train), len(dev)) == OFFICIAL_ROWS and
            [row for _, _, row in dev] == [tuple(r) for r in tsv(JOB / "data/dev.tsv", 3)],
            "wrong inventory")
    old = [tuple(r) for r in tsv(JOB / "data/train.tsv", 3)]
    require(len(old) == 32768, "incomplete old sample")
    parts, eligible = folds(train, dev, old, set(read(out / "excluded.json")))
    require(eligible == meta["eligible"], "eligible inventory changed")
    stats = {}
    for name, part in parts.items():
        with (out / (name + ".tsv")).open("x", encoding="utf-8") as stream:
            for _, _, row in part:
                stream.write("\t".join(row) + "\n")
        stats[name] = dict(articles=len({t for t, _, _ in part}),
                           passages=len({ck for _, ck, _ in part}), questions=len(part))
    write(out / "pool.json", dict(pool=sum(stats[n]["questions"] for n in FOLDS), folds=stats))


def labels(out, names):
    """Release only the requested folds. The two blind folds are joined after lock."""
    wanted = {name: {row[0] for row in tsv(out / (name + ".tsv"), 3)} for name in names}
    ids = set.union(*wanted.values())
    gold = {}
    if "dev" in names:
        for qid, info in read(JOB / "data/dev.json").items():
            gold[qid] = [key(info["article"]), info["answers"]]
    for article in read_source(TRAIN)[0]:
        title = key(clean(article["title"]))
        for par in article["paragraphs"]:
            for entry in par["qas"]:
                qid = entry["id"]
                if qid not in ids:
                    continue
                refs = [clean(a["text"]) for a in entry["answers"]]
                require(entry["is_impossible"] == (not refs) and qid not in gold, "invalid truth")
                gold[qid] = [title, refs]
    require(set(gold) == ids, "incomplete truth")
    return {name: {qid: gold[qid] for qid in wanted[name]} for name in names}


if __name__ == "__main__":
    action, dest = sys.argv[1:]
    out = Path(dest)
    if action == "eligibility":
        n = read(JOB / "data/dataset.json")["dropped"].get("reserved_or_invalid_answer", 0)
        write(out / "excluded.json", list(invalid_ids(read_source(TRAIN)[0])) if n else [])
    elif action == "inventory":
        prepare(out)
    else:
        folds_to_join = {"fit": FOLDS[:2], "thresholds": ["calibrate"]}[action]
        for name, data in labels(out, folds_to_join).items():
            write(out / (name + ".truth"), data)
