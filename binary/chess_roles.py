"""156. Exact scoring and one-shot launcher. Only aggregate counts leave the engine."""
import argparse
import json
import platform
import re
import resource
import subprocess
import time
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

ARMS = ("R2", "R1", "flat", "shuffle", "flat_vote", "R2_vote", "blind")
CONTROLS = ("R1", "flat", "shuffle", "flat_vote", "blind")
TURNS = ("white", "black")
SAMPLES = ("orbits", "boards")


def require(test, message):
    if not test:
        raise ValueError(message)


def mean(values):
    values = list(values)
    return sum(values, Fraction()) / len(values) if values else None


def display(x):
    """Only round the report. All pass decisions use exact fractions."""
    if x is None:
        return None
    milli = round(1000 * x)
    return ("-" if milli < 0 else "") + f"{abs(milli)//1000}.{abs(milli)%1000:03}"


def balance(c):
    # Columns are predictions no, unknown, yes. Rows are false then true.
    n0, n1 = sum(c[:3]), sum(c[3:6])
    if not n0 or not n1:
        return None
    return 50 * (Fraction(c[0] - c[2], n0) + Fraction(c[5] - c[3], n1))


def fields(labels, raw):
    return dict(zip(labels.split(), map(int, raw), strict=True))


def parse(lines, smoke):
    out = {"plans": {}, "refinements": []}
    samples = {(s, t): {"missing_keys": {}, "questions": defaultdict(dict)}
               for s in SAMPLES for t in TURNS}
    for line in lines.splitlines():
        kind, *v = line.split("\t")
        if kind == "refine":
            out["refinements"].append(fields("depth classes witnesses", v))
        elif kind == "plan":
            require(v[0] not in out["plans"], "duplicate planner")
            out["plans"][v[0]] = fields(
                "roles edges packed_bytes option_errors outcome_errors distance_errors "
                "move_set_errors unavailable removed introduced", v[1:])
        elif kind == "test":
            samples[tuple(v[:2])].update(fields(
                "roots no_questions roots_with_novel_targets novel_targets targets", v[2:]))
        elif kind == "missing":
            samples[tuple(v[:2])]["missing_keys"][v[2]] = int(v[3])
        elif kind == "question":
            row = samples[tuple(v[:2])]["questions"][int(v[2])]
            require(v[3] not in row and len(v) == 11, "duplicate or malformed row")
            row[v[3]] = list(map(int, v[4:]))
        else:
            labels = {
                "rook_check": "states R2",
                "raw": "states live edges action_bytes packed_bytes draws longest_mate",
                "symmetry": "orbits split_boards multi_terminal multi_playable multi_choice",
                "example": "orbits black_to_move min_moves max_moves options optimal_options",
                "fit": "R2_keys R1_keys flat_keys target_vocabulary",
                "proofs": "witnesses rounds_including_stability_check",
            }
            require(kind not in out, "duplicate summary")
            out[kind] = fields(labels[kind], v)

    plans = out["plans"]
    if not smoke:
        require(list(plans) == ["R2", "R4", "R6", "R8", "stable", "scrambled"],
                "missing planning arm")
        require(out["raw"]["live"] == 398828, "wrong reference game")
    else:
        require(out["rook_check"] == {"states": 399113, "R2": 47}, "rook smoke")
    prev = None
    for label, arm in plans.items():
        if prev is not None and label != "scrambled":
            require(prev + arm["introduced"] - arm["removed"] == arm["move_set_errors"],
                    "inconsistent error transitions")
        prev = arm["move_set_errors"]
    stable = plans["stable"]
    require(stable["roles"] == plans["scrambled"]["roles"], "scramble changed sizes")
    require(stable["roles"] == out["refinements"][0]["classes"] + out["proofs"]["witnesses"],
            "missing separation evidence")
    require(out["symmetry"]["split_boards"] == 0, "a symmetry orbit split")
    out["planning_pass"] = (stable["roles"] < out["raw"]["states"]
                            and all(stable[k] == 0 for k in (
                                "option_errors", "outcome_errors", "distance_errors",
                                "move_set_errors", "unavailable"))
                            and plans["scrambled"]["move_set_errors"] > 0)
    return out, samples


def arm_scores(rows, arm):
    valid = {q: balance(r[arm]) for q, r in rows.items() if balance(r[arm]) is not None}
    counts = [sum(rows[q][arm][j] for q in valid) for j in range(7)]
    zero = mean(100 * Fraction(rows[q][arm][0] - rows[q][arm][2],
                               sum(rows[q][arm][:3])) for q in valid)
    one = mean(100 * Fraction(rows[q][arm][5] - rows[q][arm][3],
                              sum(rows[q][arm][3:6])) for q in valid)
    return valid, {
        "score": display(mean(valid.values())), "on_no": display(zero), "on_yes": display(one),
        "correct": counts[0] + counts[5], "wrong": counts[2] + counts[3],
        "unknown": counts[1] + counts[4], "different_from_R2": counts[6],
    }


def by_turn(sample):
    rows = sample["questions"]
    require(set(sample["missing_keys"]) == set(ARMS) and rows, "incomplete forecast")
    for r in rows.values():
        require(set(r) == set(ARMS), "missing arm")
        require(all(min(v) >= 0 and v[6] <= sum(v[:6]) for v in r.values()), "bad counts")
        require(len({(sum(v[:3]), sum(v[3:6])) for v in r.values()}) == 1, "unequal masks")
        require(r["R2"][6] == 0, "R2 changed against itself")
        blind = r["blind"]
        require(sum(blind[j] + blind[j+3] > 0 for j in range(3)) <= 1, "blind saw a board")
    values, scores = {}, {}
    for arm in ARMS:
        values[arm], scores[arm] = arm_scores(rows, arm)
    require(all(x == 0 for x in values["blind"].values()), "nonzero blind score")
    used = sorted(values["R2"])
    best = max(used, key=values["R2"].get, default=None)
    result = {k: v for k, v in sample.items() if k != "questions"}
    result.update({
        "arms": scores, "both_answers": used, "best_R2_question": best,
        "excluded": {q: [sum(r["R2"][:3]), sum(r["R2"][3:6])]
                     for q, r in rows.items() if q not in used},
        "R2_better_equal_worse": {}, "without_best": {},
    })
    for arm in ARMS:
        diffs = [values["R2"][q] - values[arm][q] for q in used]
        result["R2_better_equal_worse"][arm] = [
            sum(x > 0 for x in diffs), diffs.count(0), sum(x < 0 for x in diffs)]
        result["without_best"][arm] = display(mean(values[arm][q] for q in used if q != best))
    return result, values


def decision(scores):
    if any(scores[a] is None for a in ("R2", *CONTROLS)):
        return None
    return scores["R2"] >= 1 and all(scores["R2"] - scores[a] >= 1 for a in CONTROLS)


def combine(samples):
    result, values = {}, {}
    for turn in TURNS:
        result[turn], values[turn] = by_turn(samples[turn])

    def average(skip=None):
        scores = {}
        for arm in ARMS:
            turns = [mean(x for q, x in values[t][arm].items() if (t, q) != skip) for t in TURNS]
            scores[arm] = None if None in turns else mean(turns)
        return scores

    scores = average()
    result["equal_turns"] = {a: display(x) for a, x in scores.items()}
    result["meets_rule"] = decision(scores)
    # Remove one question, keep the two turn weights equal. Also report
    # each turn's own trimmed result and every one-question omission.
    questions = [(t, q) for t in TURNS for q in values[t]["R2"]]
    if questions:
        best = max(questions, key=lambda x: values[x[0]]["R2"][x[1]])
        trimmed = average(best)
        result["without_best"] = {
            "removed": best, "scores": {a: display(x) for a, x in trimmed.items()},
            "meets_rule": decision(trimmed),
        }
        result["omissions_passing"] = sum(decision(average(x)) is True for x in questions)
    return result


def report(lines, smoke):
    out, samples = parse(lines, smoke)
    for s in SAMPLES:
        out[s] = combine({turn: samples[s, turn] for turn in TURNS})
    out["transfer_pass"] = out["orbits"]["meets_rule"]
    if smoke:
        require(out["planning_pass"] and out["transfer_pass"], "synthetic pipeline fixture")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--mode", choices=["smoke", "full"], required=True)
    args = parser.parse_args()
    require(re.fullmatch("[0-9a-f]{40}", args.revision), "need full revision")
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic_ns()
    raw = subprocess.check_output([str(args.exe.resolve()), "--" + args.mode], text=True)
    elapsed = time.monotonic_ns() - start
    data = report(raw, args.mode == "smoke")
    data.update({
        "mode": args.mode, "revision": args.revision, "python": platform.python_version(),
        "engine_ms": elapsed // 1000000,
        "peak_engine_kib_linux": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
        "planning_seed": 15601, "transfer_seed": 15602, "synthetic_seed": 15603,
    })
    with (args.out / "summary.json").open("x") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")
    # Keep per-question test totals local for an independent audit.
    (args.out / "counts.tsv").write_text(raw)
    print(args.mode, "complete")


if __name__ == "__main__":
    main()
