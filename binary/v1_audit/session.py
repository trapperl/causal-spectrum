"""V1 integration oracle for a finite, fully specified development routing.

Compute each expectation afresh from the public observation ledger. No model
imports, learned weights, private data, persistent prediction state or RNG.
"""

from fractions import Fraction


def ratio(x):
    return [x.numerator, x.denominator]


def fixture():
    # One row per requested and applied pulse, plus two pen rows. 0=left,
    # 1=right. The fixture deliberately supplies the source-target mapping.
    sequences = {
        ("rig", 0): [0] * 9 + [1] * 3,
        ("rig", 1): [0, 1, 1, 1],
        ("rig", 2): [1] * 9 + [0] * 3,
        ("pen", 0): [0, 1, 1],
        ("pen", 1): [0, 0, 0],
    }
    events = []
    for pos in range(12):
        for (source, key), values in sequences.items():
            if pos < len(values):
                events.append(dict(id=len(events), source=source, key=key, turn=values[pos]))
    # Missing is not a zero. Neither example can contribute a turn count.
    for source in ("rig", "pen"):
        events.append(dict(id=len(events), source=source, key=0, turn=None))
    return events


def reference(events, link, goal, legal):
    """Marginalize a two-label, two-mark law with exact integer fractions."""
    if len({e["id"] for e in events}) != len(events):
        raise ValueError("duplicate observation ID")

    def counts(source, key):
        return [sum((e["source"], e["key"], e["turn"]) == (source, key, v)
                    for e in events) for v in range(2)]

    rig = [counts("rig", k) for k in range(3)]
    ink = [counts("pen", k) for k in range(2)]
    # Uniform parent. The link controls only the predictive prior for pen.
    motion = [Fraction(left+4, left+right+8) for left, right in rig]
    parent = motion[0] if link else Fraction(1, 2)
    turn = [(left+8*parent)/(left+right+8) for left, right in ink]
    prior = [(sum(row)+4) for row in ink]
    joint = [[Fraction(mass, sum(prior))*x for x in (p, 1-p)]
             for mass, p in zip(prior, turn, strict=True)]
    if sum(map(sum, joint)) != 1:
        raise ArithmeticError("joint law lost mass")
    names = [joint[0][v] / (joint[0][v] + joint[1][v]) for v in range(2)]
    score = [p if goal == 0 else 1-p for p in motion]
    chosen = min(legal, key=lambda k: (-score[k], k))
    return dict(
        rig=rig, pen=ink, rig_left=list(map(ratio, motion)), action=chosen,
        donor_ids=sorted(e["id"] for e in events if link and e["source"] == "rig"
                         and e["key"] == 0 and e["turn"] is not None),
        pen_left=list(map(ratio, turn)),
        draw_x=[9 if p >= 1-p else 11 for p in turn],
        joint=[[ratio(x) for x in row] for row in joint],
        name_zero=list(map(ratio, names)),
    )


def script():
    """Yield (process, input, expected). Each process starts without memory."""
    ack = {"ok": True}
    all_actions = [0, 1, 2]

    def query(proc, ledger, link=True, goal=0, legal=None):
        menu = all_actions if legal is None else legal
        return (proc, dict(op="query", goal=goal, legal=menu),
                reference(ledger, link, goal, menu))

    def step(proc, ledger, turn, after):
        # Request the commitment first. Never send the future in this message.
        test = query(proc, ledger)
        yield test
        selected = test[2]["action"]
        event = dict(id=len(ledger), source="rig", key=selected, turn=turn)
        ledger.append(event)
        yield proc, dict(op="observe", event=event), ack
        if after:
            yield query(proc, ledger)

    base = fixture()
    yield "start", dict(op="new"), ack
    yield "start", dict(op="observe_many", events=base), ack
    yield query("start", base)
    yield query("start", base, goal=1)
    yield query("start", base, legal=[2, 1])  # best action is unavailable
    yield "start", dict(op="link", enabled=False), ack
    yield query("start", base, False)
    yield "start", dict(op="link", enabled=True), ack
    yield query("start", base)
    yield "start", dict(op="save", slot="before"), ack

    # Continue in this process, and repeat the same four steps from disk.
    for proc in ("start", "repeat"):
        ledger = base.copy()
        if proc != "start":
            yield proc, dict(op="load", slot="before"), ack
        for _ in range(4):
            yield from step(proc, ledger, 1, True)
        if proc == "repeat":
            yield proc, dict(op="save", slot="after"), ack

    yield "restore", dict(op="load", slot="after"), ack
    yield query("restore", ledger)
    yield "restore", dict(op="link", enabled=False), ack
    yield query("restore", ledger, False)
    yield "restore", dict(op="link", enabled=True), ack
    yield query("restore", ledger)

    # Different real outcome, identical first decision. A later observation
    # must not change an earlier prediction or either of the other pulse rows.
    yield "branch", dict(op="load", slot="before"), ack
    other = base.copy()
    yield from step("branch", other, 0, True)
    yield "branch", dict(op="observe", event=other[-1]), {"ok": False}
    yield query("branch", other)
    yield "branch", dict(op="load", slot="before"), ack
    yield query("branch", base)


def hand_checks():
    """Independent literal landmarks. Do not rely on Python assert."""
    def landmark(events, enabled, want):
        v = reference(events, enabled, 0, [0, 1, 2])
        got = (v["rig_left"][0], v["pen_left"][0], v["draw_x"][0])
        if got != want:
            raise ArithmeticError((got, want))

    events = fixture()
    landmark(events, True, ([13, 20], [31, 55], 9))
    landmark(events, False, ([13, 20], [5, 11], 11))
    flipped = [dict(e, turn=1-e["turn"]) if e["source"] == "rig" and
               e["key"] == 0 and e["turn"] is not None else e for e in events]
    landmark(flipped, True, ([7, 20], [19, 55], 11))
    for _ in range(4):
        events.append(dict(id=len(events), source="rig", key=0, turn=1))
    landmark(events, True, ([13, 24], [16, 33], 11))
