"""Independent scorer for 168 section 8B. Consume predictions only after lock.

All decisions use exact integer or rational arithmetic. Fractions in the JSON
are [numerator, denominator]. Only summaries, never individual trials, leave
the scorer. The learned graph and generator are deliberately not imported.
"""

from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations

L = 1 << 24
CHANNELS = ("text", "image", "sound")
SLICES = ((0, 2), (2, 6), (6, 10))
ARMS = ("full", "flat", "one", "unmerged", "broken", "expire", "direct", "shuffled",
        "no_text", "no_image", "no_sound", "cut1", "cut2", "cut_both", "stream")
SCOPES = ("novel", "seen", "all", "middle")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def ratio(x):
    return [x.numerator, x.denominator]


def _score_byte(q, answer, depth):
    check(type(depth) is int and 0 <= depth <= 7, "invalid dependency depth")
    q = tuple(q)
    check(len(q) == 256 and all(type(p) is int and p >= 0 for p in q) and sum(q) == L,
          "bad full-byte distribution")
    highest = max(q)
    tie = q.count(highest) != 1
    correct = not tie and q[answer] == highest
    # Expand sum_b (q_b - L * 1[b == answer])**2, including all wrong bytes.
    loss = L * L + sum(p * p for p in q) - 2 * L * q[answer]
    return correct, tie, correct and depth >= 3, loss


def _check_panel(test):
    check(len(test) == 576, "incomplete test")
    grouped = defaultdict(list)
    cue_to_u = {}
    for t in test:
        check(isinstance(t.cue, bytes) and len(t.cue) == 10 and t.channel in range(3)
              and t.u in range(16) and t.action in range(256) and t.answer in range(256)
              and t.level in (2, 3) and (t.level == 3 or not t.novel), "malformed trial")
        check(cue_to_u.setdefault(t.cue, t.u) == t.u, "inconsistent cue grouping")
        grouped[t.action].append(t)
    check(len(grouped) == 3 and len(cue_to_u) == 192, "bad test support")
    check(Counter(rows[0].level for rows in grouped.values()) == {2: 2, 3: 1},
          "wrong number of probes")
    for rows in grouped.values():
        check(len(rows) == len({t.cue for t in rows}) == 192
              and len({(t.channel, t.level) for t in rows}) == 1
              and len({(t.u, t.novel, t.answer) for t in rows}) == 16
              and Counter(t.u for t in rows) == {k: 12 for k in range(16)},
              "inconsistent test action")
        if rows[0].level == 3:
            for flag in (True, False):
                counts = Counter(t.answer for t in rows if t.novel == flag)
                check(sorted(counts.values()) == [24, 72], "imbalanced final split")
            check(sorted(Counter(t.answer for t in rows).values()) == [48, 144],
                  "inconsistent final orientation")
        else:
            check(sorted(Counter(t.answer for t in rows).values()) == [96, 96],
                  "imbalanced intermediate test")


def _stats(test, results, indices):
    # Balance the two answers separately within each action. Each intermediate
    # action has the same number of trials. Do not pool channel-specific bytes.
    total, hit = Counter(), Counter()
    for i in indices:
        t = test[i]
        key = (t.action, t.answer)
        total[key] += 1
        hit[key] += results[i][0]
    n = len(indices)
    return dict(n=n, hits=sum(hit.values()), ties=sum(results[i][1] for i in indices),
                traced=sum(results[i][2] for i in indices),
                accuracy=ratio(sum(F(hit[k], total[k]) for k in total) / len(total)),
                brier=ratio(F(sum(results[i][3] for i in indices), n * L * L)))


def _pairs(test, indices):
    # Every eligible unordered pair once, including pairs crossing the split.
    out = {}
    for name, (lo, hi) in zip(CHANNELS, SLICES):
        buckets = defaultdict(list)
        for i in indices:
            cue = test[i].cue
            buckets[cue[:lo] + cue[hi:]].append(i)
        out[name] = [(i, j) for bucket in buckets.values() for i, j in combinations(bucket, 2)
                     if test[i].answer != test[j].answer and test[i].cue != test[j].cue]
    return out


def _world(test, by_arm):
    _check_panel(test)
    check(set(by_arm) == set(ARMS), "wrong set of comparison arms")
    final = [i for i, t in enumerate(test) if t.level == 3]
    groups = {"all": final, "novel": [i for i in final if test[i].novel],
              "seen": [i for i in final if not test[i].novel],
              "middle": [i for i, t in enumerate(test) if t.level == 2]}
    pairs = _pairs(test, final)
    counts = {c: {"n": len(pairs[c]), "both": {}} for c in CHANNELS}
    arms = {}
    for arm in ARMS:
        preds = by_arm[arm]
        check(len(preds) == len(test), "wrong prediction count")
        rows = [_score_byte(q, t.answer, depth) for t, (q, depth) in zip(test, preds)]
        arms[arm] = {s: _stats(test, rows, groups[s]) for s in SCOPES}
        for c, matching in pairs.items():
            counts[c]["both"][arm] = sum(rows[i][0] and rows[j][0] for i, j in matching)
    return dict(output=CHANNELS[test[final[0]].channel], arms=arms, pairs=counts)


def _average(records):
    check(records and len({r["n"] for r in records}) == 1, "unequal test sizes")
    result = {k: sum(r[k] for r in records) for k in ("n", "hits", "traced", "ties")}
    for k in ("accuracy", "brier"):
        result[k] = ratio(sum(F(*r[k]) for r in records) / len(records))
    return result


def _combine(worlds):
    arms = {a: {s: _average([w["arms"][a][s] for w in worlds]) for s in SCOPES}
            for a in ARMS}
    pairs = {}
    for c in CHANNELS:
        cells = [w["pairs"][c] for w in worlds]
        pairs[c] = dict(n=sum(p["n"] for p in cells), minimum=min(p["n"] for p in cells),
                        both={a: sum(p["both"][a] for p in cells) for a in ARMS})
    return dict(world_count=len(worlds), arms=arms, pairs=pairs)


def _evaluate(worlds):
    result = _combine(worlds)
    result["worlds"] = worlds
    result["by_output"] = {c: _combine([w for w in worlds if w["output"] == c])
                           for c in CHANNELS}
    primary = {a: result["arms"][a]["novel"] for a in ARMS}
    full = primary["full"]
    acc = F(*full["accuracy"])
    lead = {a: acc - F(*primary[a]["accuracy"]) for a in ARMS}
    gain = {a: F(*primary[a]["brier"]) - F(*full["brier"]) for a in ARMS}
    good = sum(F(*w["arms"]["full"]["novel"]["accuracy"]) >= F(9, 10) for w in worlds)
    cells = list(result["pairs"].values())
    adequate = all(p["minimum"] >= 32 for p in cells)
    traced = full["hits"] > 0 and 10 * full["traced"] >= 9 * full["hits"]
    result["primary"] = dict(worlds_at_90=good, trace_pass=traced,
                             accuracy_gain={a: ratio(x) for a, x in lead.items()},
                             brier_reduction={a: ratio(x) for a, x in gain.items()})
    # The caller must check walked row use and charged storage independently.
    result["gates"] = dict(
        compounding=(acc >= F(19, 20) and good >= 14 and traced
                     and all(lead[a] >= F(1, 10) for a in ("flat", "one", "broken"))
                     and all(lead[a] >= F(1, 20) for a in ("cut1", "cut2"))),
        pair_coverage=adequate,
        channels=(adequate and all(10 * p["both"]["full"] >= 9 * p["n"] for p in cells)
                  and all(lead["no_" + c] >= F(1, 10) for c in CHANNELS)),
        walk_numeric=all(gain[a] >= F(1, 1000) and lead[a] >= 0 for a in ("direct", "shuffled")),
        merge_accuracy=lead["unmerged"] >= -F(1, 100))
    return result


def aggregate(world_rows):
    """Grade a locked sequence of (test, arm -> ordered (mass, depth) rows)."""
    worlds = [_world(test, predictions) for test, predictions in world_rows]
    sizes = [sum(w["output"] == c for w in worlds) for c in CHANNELS]
    check(len(worlds) == 16 and sorted(sizes) == [5, 5, 6], "wrong world or channel count")
    return _evaluate(worlds)


def _fmt(value, places=2, scale=100):
    x = F(*value) * scale * (10 ** places)
    k = (abs(x.numerator) * 2 + x.denominator) // (2 * x.denominator)
    unit = 10 ** places
    return ("-" if x < 0 and k else "") + str(k // unit) + "." + str(k % unit).zfill(places)


def report(result):
    """Return compact Markdown. Job-level status, cost and memory are separate."""
    g = result["gates"]
    primary = result["primary"]
    f = result["arms"]["full"]["novel"]
    compound = "yes" if g["compounding"] else "no"
    channels = "yes" if g["channels"] else "no" if g["pair_coverage"] else "insufficient"
    lines = [
        "## Does the model reuse learned classes?",
        "",
        f"**Compounding {compound}. Three-channel dependence {channels}.** "
        f"The full model reached {_fmt(f['accuracy'])}% mean balanced accuracy on combinations "
        f"withheld from the final action. {primary['worlds_at_90']}/16 worlds reached 90%. "
        f"Of {f['hits']} correct primary decisions, {f['traced']} used two successive promotions.",
        "",
        "Scoring requires a unique best byte among all 256. Each answer gets equal weight within "
        "an action and each world gets equal weight. The primary set has 96 trials per world. "
        "The other 96 have fresh input spellings of combinations seen with the final action. "
        "All 192 inputs previously appeared on elementary probes. Brier scores cover the full byte law.",
        "",
        "| Arm | Primary % | Other % | All % | Intermediate % | Primary Brier | Full lead (points) | Ties on primary |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"
    ]
    for a in ARMS:
        arm = result["arms"][a]
        cells = [_fmt(arm[s]["accuracy"]) for s in SCOPES]
        cells.extend([_fmt(arm["novel"]["brier"], 6, 1),
                      _fmt(primary["accuracy_gain"][a]), str(arm["novel"]["ties"])])
        lines.append("| " + " | ".join([a] + cells) + " |")
    lines.extend([
        "", "## Matched cue changes", "",
        "All unordered pairs among the 192 final trials that differ within only the named channel "
        "and have opposite outcomes count. Cells show pairs with both decisions correct over all "
        "qualifying pairs. The minimum is the fewest qualifying pairs in any world.",
        "",
        "| Cue changed | Both correct | Minimum | Drop on removal (points) | Text output | Image output | Sound output |",
        "|---|---:|---:|---:|---:|---:|---:|"])
    for c in CHANNELS:
        p = result["pairs"][c]
        sub = [result["by_output"][out]["pairs"][c] for out in CHANNELS]
        per_channel = [str(r["both"]["full"]) + "/" + str(r["n"]) for r in sub]
        lines.append(f"| {c} | {p['both']['full']}/{p['n']} | {p['minimum']} | "
                     + _fmt(primary["accuracy_gain"]["no_" + c]) + " | "
                     + " | ".join(per_channel) + " |")
    lines.extend(["", "| Final response channel | Worlds | Full primary % | Primary Brier |",
                  "|---|---:|---:|---:|"])
    for c in CHANNELS:
        out = result["by_output"][c]
        stats = out["arms"]["full"]["novel"]
        lines.append(f"| {c} | {out['world_count']} | {_fmt(stats['accuracy'])} | "
                     f"{_fmt(stats['brier'], 6, 1)} |")
    lines.extend(["", "## Primary balanced accuracy by world", "",
                  "| World | Full % | Flat % | One promotion % | Broken % | Cut 1 % | Cut 2 % |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for i, w in enumerate(result["worlds"], 1):
        values = [_fmt(w["arms"][a]["novel"]["accuracy"])
                  for a in ("full", "flat", "one", "broken", "cut1", "cut2")]
        lines.append(f"| {i} | " + " | ".join(values) + " |")
    lines.extend(["", "The full model's primary Brier reduction was "
                  + _fmt(primary["brier_reduction"]["direct"], 6, 1) + " against direct and "
                  + _fmt(primary["brier_reduction"]["shuffled"], 6, 1) + " against shuffled. "
                  "Walk credit also requires active use. These controlled worlds test composition "
                  "of sensor values. They do not establish natural language or perceptual ability.", ""])
    return "\n".join(lines)
