"""Search for and recheck local edits, then learn when they are worth using."""

from . import stream
from .arena144 import CHAMPION, STRIDE
from .edits144 import proposals
from .landmarks144 import RouteMap
from .reflex144 import Change, Reflex, allowed, pad, paired


FORKS = (64, 128, 192, 256, 320, 384, 448, 496, 528, 544)
N_MAP, ROUNDS, CHILDREN = 1536, 2, 12
MAP_FIRST, CHECK_FIRST = 15410001, 15420001
LESSONS = range(15430001, 15430161)
TUNE = range(15440001, 15440161)
CHECK = 64


def baseline(arena, plan, seeds):
    return arena.play([(s, pad(plan), True, None) for s in seeds])


def compare(bases, trials):
    if not bases or len(bases) != len(trials):
        raise ValueError("Incomplete comparison")
    stats = {}
    for short in (True, False):
        both = gained = lost = 0
        for base, alt in zip(bases, trials, strict=True):
            if base.seed != alt.seed:
                raise ValueError("Mismatched starts")
            b = base.by544 if short else base.status == "exit"
            a = alt.by544 if short else alt.status == "exit"
            both += int(b and a)
            gained += int(a and not b)
            lost += int(b and not a)
        stats["by544" if short else "by640"] = dict(
            games=len(bases), base=both+lost, player=both+gained, both=both,
            gained=gained, lost=lost, neither=len(bases)-both-gained-lost)
    return stats


def paired_games(arena, bases, plans):
    """Run alternatives against actual training starts and check causal prefixes."""
    jobs, keys = [], []
    # No need to run past an exit, death or timeout already observed.
    table = {key: list(bases) for key in plans}
    for i, ref in enumerate(bases):
        for key, plan in plans.items():
            at = key[0]
            if ref.steps <= at:
                continue
            keys.append((key, i))
            jobs.append((ref.seed, pad(plan), True, None))
    for (key, i), trial in zip(keys, arena.play(jobs), strict=True):
        if not paired(bases[i], trial, key[0]):
            raise RuntimeError("Missing pre-action history")
        table[key][i] = trial
    return table


def score(report, *, discovery=False):
    # Candidate search asks which failed starts are recoverable. Policy
    # selection later pays full price for harm on a natural mix of starts.
    def value(row):
        return (2 if discovery else 1)*row["gained"] - row["lost"]
    a, b = report["by544"], report["by640"]
    return (value(a), value(b), -a["lost"], -b["lost"])


def screen(arena, plan, examples, previous, generation):
    """A small challenge set includes positive controls plus difficult starts."""
    misses = [r for r in examples if not r.by544]
    wins = [r for r in examples if r.by544]
    offset = 12*generation
    subset = misses[offset:offset+12] + wins[offset:offset+4]
    if not subset:
        raise RuntimeError("No new practice examples")
    edits = {}
    for at in FORKS:
        parents = [previous[at]] if at in previous else []
        for index, candidate in enumerate(proposals(plan, at, CHILDREN,
                                                    144000+generation*1000+at, parents)):
            edits[at, index] = candidate
    trials = paired_games(arena, subset, edits)
    shortlisted = {}
    for at in FORKS:
        def rank(key):
            return score(compare(subset, trials[key]), discovery=True)
        best = sorted((k for k in edits if k[0] == at), key=rank, reverse=True)[:2]
        for key in best:
            shortlisted[key] = edits[key]
        if at in previous:
            shortlisted[at, -1] = previous[at]
    return shortlisted


def challenge(arena, plan, shortlisted, generation):
    first = CHECK_FIRST + generation*CHECK
    bases = baseline(arena, plan, range(first, first+CHECK))
    trials = paired_games(arena, bases, shortlisted)
    report, accepted = {}, {}
    for at in FORKS:
        scores = {k: compare(bases, results) for k, results in trials.items() if k[0] == at}
        # Preserve the incumbent on ties. A specialist may be useful even
        # when applying it blindly would lose wins on other histories.
        top = max(scores, key=lambda k: (score(scores[k], discovery=True), k[1] == -1))
        row = scores[top]
        keep = row["by640"]["gained"] > 0 or row["by544"]["gained"] > 0
        if keep:
            accepted[at] = shortlisted[top]
        report[str(at)] = dict(**row, retained=keep, incumbent=top[1] == -1)
    return accepted, report


def matrix(arena, champion, alternatives, seeds):
    bases = baseline(arena, champion, seeds)
    candidates = {(at, 0): p for at, p in alternatives.items()}
    table = paired_games(arena, bases, candidates)
    return bases, {at: rows for (at, _), rows in table.items()}


def tune(policy, bases, table):
    """Replay one-switch decisions from a complete validation outcome table.

    A switch commits through the end. Its measured continuation is therefore
    exactly the one the policy would have executed for this shared history.
    """
    votes = []
    for ref in bases:
        votes.append([(at, policy.inspect(ref.trail[:at//STRIDE+1], at))
                      for at in sorted(policy.changes) if ref.steps > at])
    fixed = {-1: compare(bases, bases), **{at: compare(bases, v) for at, v in table.items()}}
    best_fixed = max(fixed, key=lambda at: score(fixed[at]))
    options = []
    # 101 means no intervention. Always prefer doing less for tied results.
    for threshold in (101, 85, 70, 55, 40):
        for support in ((1,) if threshold == 101 else (3, 2, 1)):
            choices = [next((at for at, vote in row if allowed(vote, threshold, support)), -1)
                       for row in votes]
            outcomes = [table[at][i] if at >= 0 else bases[i] for i, at in enumerate(choices)]
            stats = compare(bases, outcomes)
            options.append(dict(threshold=threshold, support=support,
                                switches=sum(at >= 0 for at in choices), **stats))
    best = max(options, key=lambda opt: (score(opt), -opt["switches"]))
    policy.threshold, policy.support = best["threshold"], best["support"]
    return dict(fixed_at=best_fixed, fixed=fixed[best_fixed], adaptive=best, options=options)


def train(arena, champion, root, summary, save):
    examples = baseline(arena, champion, range(MAP_FIRST, MAP_FIRST+N_MAP))
    chart = RouteMap.fit([(r.trail[:CHAMPION//STRIDE], r.by544) for r in examples])
    summary["map_training"] = dict(games=len(examples), wins=sum(r.by544 for r in examples),
                                   observations=sum(len(r.trail[:CHAMPION//STRIDE])
                                                    for r in examples))
    save("landmarks")
    bank = {}
    for generation in range(ROUNDS):
        candidates = screen(arena, champion, examples, bank, generation)
        bank, results = challenge(arena, champion, candidates, generation)
        summary["rounds"].append(results)
        stream.save(root / f"generation-{generation+1}.json", {str(k): v for k, v in bank.items()})
        save(f"challenge {generation+1}")

    refs, outcomes = matrix(arena, champion, bank, LESSONS)
    changes = []
    summary["lessons"] = {}
    for at, alternatives in outcomes.items():
        correction = Change.fit(chart, at, pad(bank[at]), zip(refs, alternatives, strict=True))
        if correction is not None:
            changes.append(correction)
            summary["lessons"][str(at)] = dict(pairs=len(correction.cases),
                                               **compare(refs, alternatives))
    policy = Reflex(champion, chart, changes)
    save("paired learning")
    refs, outcomes = matrix(arena, champion, bank, TUNE)
    summary["validation"] = tune(policy, refs, outcomes)
    fixed_at = summary["validation"]["fixed_at"]
    fixed = pad(bank[fixed_at] if fixed_at != -1 else champion)
    save("validation")
    return policy, fixed
