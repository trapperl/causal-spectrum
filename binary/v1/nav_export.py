"""Pack finished navigation trials for V1: nav_export.py OUT 144-FOLDER 145-FOLDER

Reads audit.json and model.json from each folder. Each start keeps its camera
and sound samples and the buttons planned at the time of each sample. The
trials checked every executed button against the plan as they ran. The output
holds private recordings. Keep it on this computer.
"""
import json
import struct
import sys

NAMES = ["TURN_RIGHT", "TURN_LEFT", "MOVE_FORWARD", "MOVE_BACKWARD", "MOVE_RIGHT", "MOVE_LEFT", "ATTACK", "USE", "SPEED"]
STEP = 16


def starts(folder, which):
    model = json.load(open(folder + "/model.json"))["model"]
    for row in json.load(open(folder + "/audit.json")):
        if which == 144:
            plan, changes = model["champion"], {c["at"]: c["plan"] for c in model["changes"]}
            changes = [(row["choice"], changes[row["choice"]][row["choice"]:])] if row["choice"] >= 0 else []
            at = [i * STEP for i in range(len(row["trail"]))]
        else:
            plan = model["plan"]
            changes = [(k, model["patches"][str(k)]) for k, _ in row["choices"]]
            at = None
        yield row["seed"], plan, changes, at, row["trail"]


def main(out, first, second, offsets):
    seen, count = set(), 0
    with open(out, "wb") as f:
        for which, folder in ((144, first), (145, second)):
            for seed, plan, changes, at, trail in starts(folder, which):
                at = at or offsets[:len(trail)]
                assert seed not in seen and len(at) == len(trail)
                seen.add(seed)
                plan = [list(p) for p in plan] + [[]] * 700
                f.write(struct.pack("<IBB", seed, which - 144, len(trail)))
                for k, (t, view) in enumerate(zip(at, trail)):
                    for start, patch in changes:  # known at this sample, never before
                        if start == t:
                            plan[t:t + len(patch)] = patch
                    unknown = {b for p in plan[t:t + STEP] for b in p} - set(NAMES)
                    assert not unknown, unknown
                    halves = [sum(n in p for p in plan[t + h:t + h + 8]) for h in (0, 8) for n in NAMES]
                    whole = k + 1 < len(at) and at[k + 1] == t + STEP
                    due = t + STEP in offsets if which == 145 else t + STEP < 640
                    f.write(struct.pack("<HBB", t, whole, due) + bytes(view) + bytes(halves))
                count += 1
    print(count, "starts")


if __name__ == "__main__":
    # 145 sampled every 16 decisions up to 538, then started again from there.
    main(*sys.argv[1:4], list(range(0, 538, STEP)) + list(range(538, 634, STEP)))
