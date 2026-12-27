"""Finite bidirectional grounding of teacher phrases in native move effects."""

from collections import defaultdict

if __package__:
    from .effect_rows import EffectTable
    from . import lessons
else:
    from effect_rows import EffectTable
    import lessons


def key(facts):
    return tuple(sorted(facts.items()))


class Grounding:
    """Three nested menus of questions about a sentence in an observed lesson.

    Only one wording per fact receives an execution binding. Other wordings
    reach it through exact equality on all measured questions.
    """
    questions = ("domain", "role", "joint")

    def __init__(self, examples):
        tables = [EffectTable(self.questions[:i]) for i in range(1, 4)]
        anchors = defaultdict(set)
        for facts, phrases in examples:
            if not phrases:
                raise ValueError("Need at least one utterance")
            joint = key(facts)
            anchors[max(phrases)].add(joint)
            for text in sorted(phrases):
                answers = (facts["game"], facts["kind"], joint)
                for table in tables:
                    for q, y in zip(table.actions, answers):
                        table.add(text, q, y)
        self.levels = [t.freeze() for t in tables]
        self.table = self.levels[-1]
        self.literal, self.bindings, self.voice = {}, {}, {}
        for text, values in sorted(anchors.items()):
            # Ambiguity in any wording disqualifies that wording as an anchor.
            row = self.table.row(text, "joint")
            if len(values) == len(row) == 1:
                label = self.table.label(text)
                joint = row[0][0]
                self.literal[text] = self.bindings[label] = joint
                self.voice[joint] = text

    def decode(self, text, share=True):
        answer = (self.bindings.get(self.table.label(text)) if share
                  else self.literal.get(text))
        return None if answer is None else dict(answer)

    def say(self, facts):
        return self.voice.get(key(facts))

    def restrict(self, text, candidates, share=True):
        """Candidate values must describe the prospective action, before its selection."""
        wanted = self.decode(text, share)
        if not wanted or wanted["kind"] != "next":
            return ()
        return tuple(a for a, f in candidates.items() if wanted == f)

    def audit(self):
        result = [t.audit() for t in self.levels]
        witnesses = []
        for previous, current in zip(self.levels, self.levels[1:]):
            first = {}
            for text in current.representatives():
                other = first.setdefault(previous.label(text), text)
                a = current.probe(other, text)
                if a is not None:
                    witnesses.append([other, text, a])
                    break
        return dict(levels=result, split_examples=witnesses, anchors=len(self.literal))


def teach(facts):
    return Grounding((dict(k), lessons.phrases(dict(k))) for k in sorted(set(map(key, facts))))


def doom_facts(patch, kind):
    if len(patch) != 1:
        raise ValueError("Expected one native intervention")
    return dict(game="doom", kind=kind, **lessons._buttons(patch[0]))


def doom_decision(player, audit, model, cues, command):
    """Retrospective request audit. Only frozen pre-test evidence enters this choice."""
    base, why = player.explain(cues)
    candidates = {a: doom_facts(p, "next") for a, p in enumerate(player.patches)}
    matches = model.restrict(command, candidates)
    history = tuple(int(x > y) for x, y in zip(cues, player.limits, strict=True))
    item = next((r for r in audit["members"] if tuple(r["key"]) == history), None)
    candidate = matches[0] if len(matches) == 1 else None
    checks = item.get("action_checks", ()) if item else ()
    if candidate is None:
        verdict = "no_unique_match"
    elif not item or not item["eligible"] or len(checks) != len(candidates):
        verdict = "unsupported"
    else:
        def rate(a):
            row = item["rows"][a]
            return sum(y*n for y, n in row), sum(n for _, n in row)

        wins, count = rate(candidate)
        keep_wins, keep_count = rate(0)
        base_wins, base_count = rate(base)
        check = checks[candidate]
        if wins*keep_count <= keep_wins*count or wins*base_count < base_wins*count:
            verdict = "training_veto"
        elif check["local_net"] < 0:
            verdict = "local_loss"
        elif item["check_count"] < 2 or check["check_net"] <= 0:
            verdict = "unconfirmed"
        elif any(check[k] < checks[base][k] for k in ("local_net", "check_net")):
            verdict = "weaker_than_active"
        else:
            verdict = "supported"
    accept = verdict == "supported"
    chosen = candidate if accept else base
    return dict(accepted=accept, verdict=verdict, base=base, reason=why, chosen=chosen,
                saying=model.say(doom_facts(player.patches[chosen], "doing")),
                evidence=None if item is None else dict(n=item["n"], rows=item["rows"],
                                                        check_count=item["check_count"],
                                                        action_checks=checks))


def doom_report(directory, command):
    """Audit a prompt against the matched native outcomes of the single-fork study."""
    import json
    from pathlib import Path
    if __package__:
        from .doom.spectrum_policy import fit
    else:
        from doom.spectrum_policy import fit
    root = Path(directory)
    def load(name):
        return json.loads((root/name).read_text())
    if not load("summary.json")["complete"]:
        raise ValueError("Need complete matched Hangar trials")
    data = load("fit.json")
    patches = data["patches"]
    player, audit = fit(**data["rows"], patches=patches)
    model = teach(doom_facts(p, kind) for p in patches for kind in ("next", "doing"))
    report = dict(command=command, grammar=model.audit(), starts=0, reached=0, accepted=0, verdicts={},
                  changes=0, gained=0, lost=0, examples=[])
    for r in load("audit.json"):
        report["starts"] += 1
        if r["cues"] is None:
            continue
        report["reached"] += 1
        d = doom_decision(player, audit, model, r["cues"], command)
        a, b = d["base"], d["chosen"]
        if a != r["decisions"]["grouped"]:
            raise ValueError("Mismatched frozen baseline")
        report["accepted"] += int(d["accepted"])
        report["verdicts"][d["verdict"]] = report["verdicts"].get(d["verdict"], 0) + 1
        report["changes"] += int(b != a)
        outcome = r["by538"]
        report["gained"] += int(outcome[b] > outcome[a])
        report["lost"] += int(outcome[b] < outcome[a])
        if b != a and not report["examples"]:
            report["examples"].append(dict(d, seed=r["seed"], outcomes=outcome))
    return report
