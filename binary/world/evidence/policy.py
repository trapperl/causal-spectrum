"""Fit, calibrate, lock predictions and score in separate processes."""
from hashlib import sha256
from pathlib import Path
import sys

import gates
from common import (HERE, ROOT, ARMS, BLIND, MODES, digest, hashes, read, require, sufficient,
                    tsv, write)
sys.path.insert(0, str(HERE.parent / "distill"))
from score import f1, normalize, rounded, SCALE as M


def observations(out, name):
    records = []
    column = sha256()
    source = tsv(out / (name + ".tsv"), 3)
    trace = tsv(out / (name + ".trace"), 10)
    for (qid, text, _), fields in zip(source, trace, strict=True):
        id_, emitted, rendered, raw, begin, end, score, second, support, x = fields
        emitted, begin, end, score, second, support = map(
            int, (emitted, begin, end, score, second, support))
        x = bytes.fromhex(x)
        require(id_ == qid and 0 <= second <= score and 0 <= support <= 65536
                and emitted == int(score > 0 and support >= 32768)
                and len(x) == 40 and x[16] == min(255, support // 256), "bad trace")
        if score:
            p = text.encode()
            require(0 <= begin < end <= len(p) and p[begin:end] == raw.encode(), "bad span")
        else:
            require(begin == end == 0 and raw == "-", "bad empty span")
        require(rendered == (raw if emitted and raw != "UNKNOWN" else "-"), "bad rendering")
        column.update(f"{qid}\t{rendered}\n".encode())
        records.append(dict(id=qid, emitted=emitted, rendered=rendered, raw=raw,
                            support=support, x=x, valid=bool(score)))
    if name == "dev":
        require(column.hexdigest() == read(out / "replay.json")["student_column"],
                "instrumented replay mismatch")
    return records


def account(record, truth):
    title, answers = truth
    emitted, rendered = record["emitted"], record["rendered"]
    refs = set(map(normalize, answers)) - {""} or {""}
    value = normalize(rendered) if rendered != "-" else ""
    em = int(value in refs)
    f = max(f1(value, ref) for ref in refs)
    em0 = int("" in refs)
    u = int(not answers)
    return dict(article=title, emitted=emitted, u=u, em=em, f=f, em0=em0, f0=M * em0,
                collision=int(emitted and rendered == "-"),
                g=emitted * u * (M - f), h=emitted * (1-u) * f,
                xloss=emitted * (1-u) * M * em)


def join(records, gold):
    require(len(records) == len(gold) == len({r["id"] for r in records}), "misaligned truth")
    rows = [account(r, gold[r["id"]]) for r in records]
    u = sum(r["u"] for r in rows)
    stats = dict(articles=len({r["article"] for r in rows}), questions=len(rows),
                 answerable=len(rows)-u, unsupported=u, K=sum(r["xloss"] for r in rows)//M,
                 no_span=sum(not r["valid"] for r in records),
                 sentinel_collisions=sum(r["collision"] for r in rows),
                 emitted=sum(r["emitted"] for r in rows))
    return rows, stats


def features(records):
    return [dict(x=r["x"], support=r["support"]) for r in records if r["emitted"]]


def training_rows(out, name):
    records = observations(out, name)
    rows, stats = join(records, read(out / (name + ".truth")))
    write(out / (name + ".support"), stats)
    examples = [dict(x=r["x"], support=r["support"], **y)
                for r, y in zip(records, rows) if r["emitted"]]
    return examples, stats


def fit(out):
    discover, d = training_rows(out, "discover")
    count, c = training_rows(out, "count")
    require(sufficient(d) and sufficient(c), "insufficient fitting support")
    rankings = gates.fit(discover, count, out / "bin/forest", out / "forest.dat")
    write(out / "rankings.json", rankings)
    write(out / "frozen.json", hashes(out, ["rankings.json", "forest.dat", "bin/forest"]))


def rank(out, records):
    frozen = read(out / "frozen.json")
    require(hashes(out, frozen) == frozen, "ranking changed")
    preds = gates.predict(read(out / "rankings.json"), features(records),
                          out / "bin/forest", out / "forest.dat")
    n = sum(r["emitted"] for r in records)
    require(set(preds) == set(ARMS) and all(len(p) == n for p in preds.values()), "missing votes")
    return preds


def calibrate(out):
    records = observations(out, "calibrate")
    preds = rank(out, records)
    rows, stats = join(records, read(out / "calibrate.truth"))
    write(out / "calibrate.support", stats)
    require(sufficient(stats), "insufficient calibration support")
    labels = [r for r in rows if r["emitted"]]
    cuts = {arm: gates.calibrate(labels, predictions, stats["answerable"])
            for arm, predictions in preds.items() if arm != "constant"}
    write(out / "cuts.json", cuts)


def release(record, veto=False):
    """Return an explicit action plus bytes. Never mutate or erase the candidate."""
    if not record["emitted"] or veto:
        return [0, "UNKNOWN"]
    return [1, record["raw"]]


def decisions(records, scores, threshold):
    stream = iter(scores)
    answers = []
    for r in records:
        pred = dict(next(stream)) if r["emitted"] else None
        old = release(r)
        pair = {}
        if threshold is not None:
            for mode in MODES:
                veto = pred is not None and gates.veto(threshold, pred, mode)
                if pred is not None:
                    require(not veto or (pred["score"] > 0 and pred["status"] == "OK"),
                            "forbidden veto")
                    pred[mode] = bool(veto)
                pair[mode] = release(r, veto)
        answers.append([r["id"], old, pred, pair])
    require(next(stream, None) is None, "extra votes")
    return answers


def predict(out):
    # Save exactly one file per ranking, each containing both blind tapes.
    cuts = read(out / "cuts.json")
    require(set(cuts) == set(ARMS) - {"constant"}, "missing cutoff")
    tapes = {name: observations(out, name) for name in BLIND}
    scores = {name: rank(out, tape) for name, tape in tapes.items()}
    for arm in ARMS:
        write(out / (arm + ".pred"), {name: decisions(tape, scores[name][arm], cuts.get(arm))
                                     for name, tape in tapes.items()})
    write(out / "165.pred", {name: [[r["id"], release(r)] for r in tape]
                             for name, tape in tapes.items()})


def verify_actions(records, actions, threshold):
    checked = []
    for record, (qid, old, pred, pair) in zip(records, actions, strict=True):
        require(record["id"] == qid and old == release(record)
                and (pred is not None) == bool(record["emitted"]), "baseline drift")
        if threshold is not None:
            for mode in MODES:
                veto = pred is not None and gates.veto(threshold, pred, mode)
                if pred is not None:
                    require(pred[mode] == veto, "changed cutoff decision")
                require(pair[mode] == release(record, veto), "illegal output change")
        checked.append(pred)
    return checked


def checked_lock(out, expected):
    require(digest(out / "lock.json") == expected, "changed prediction lock")
    lock = read(out / "lock.json")
    require(lock["files"] == hashes(out, lock["files"]), "changed local file")
    require(lock["source"] == hashes(HERE.parent, lock["source"]), "changed source")
    return lock


def verify_baseline(baseline, rows, published):
    # 165 reported rendered blanks, including any literal sentinel emissions.
    for part, key, u in [("all", "all", None), ("answerable", "answerable", 0),
                         ("unsupported", "unanswerable", 1)]:
        old = baseline[part]
        collisions = sum(r["collision"] for r in rows if u is None or r["u"] == u)
        blanks = rounded(M * (old["refusals"] + collisions), old["questions"])
        require(dict(em=old["em"], f1=old["f1"], abstain=blanks) == published[key],
                "165 metric drift")


def score(out, expected):
    # Facts about the two blind tapes cannot enter the fit or the cutoff.
    import legacy
    import metrics
    import pool

    checked_lock(out, expected)
    require(legacy.verify_files() == read(out / "legacy.json"), "legacy drift")
    gold = pool.labels(out, BLIND)
    tapes = {n: observations(out, n) for n in BLIND}
    joined = {n: join(tapes[n], gold[n]) for n in BLIND}
    for n in BLIND:
        write(out / (n + ".support"), joined[n][1])
    require(all(sufficient(s) for _, s in joined.values()), "insufficient audit support")
    cuts = read(out / "cuts.json")
    rankings = read(out / "rankings.json")
    results = {}
    for name, records in tapes.items():
        baseline = read(out / "165.pred")[name]
        require(baseline == [[r["id"], release(r)] for r in records], "old actions changed")
        preds = {arm: verify_actions(records, read(out / (arm + ".pred"))[name], cuts.get(arm))
                 for arm in ARMS}
        results[name] = metrics.evaluate(joined[name][0], preds, gates.paths(rankings))
        for conflict in results[name]["collisions"]["largest"]:
            leaf = rankings["trees"]["decision"]["leaves"][conflict["cell"]]
            conflict.update(limiting=leaf["limiting"], counting=leaf["counts"],
                            articles=len(leaf["by_source"]))
    published = read(ROOT / "results/165-reader/metrics.json")
    verify_baseline(results["dev"]["165"], joined["dev"][0], published["scores"]["student"])
    results["verdict"] = metrics.verdict(results["fresh"], results["dev"])
    results.update(teacher_counts=legacy.cross_tab(), gates=gates.summary(rankings), thresholds=cuts)
    checked_lock(out, expected)
    write(out / "scores.json", results)


if __name__ == "__main__":
    action, dest, *args = sys.argv[1:]
    {"fit": fit, "calibrate": calibrate, "predict": predict, "score": score}[action](Path(dest), *args)
