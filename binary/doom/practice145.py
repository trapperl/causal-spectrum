"""Spend practice on predicted failures. Learn separate effects after a correction."""

from random import Random

from binary.consequence145 import Consequences

from .arena145 import OFFSETS, CHAMPION, LIMIT
from .edits144 import _press, _recovery
from .landmarks144 import context
from .places145 import Places
from .planner145 import Planner, pair, plan_with, fit_banks


FORKS = (256, 320, 384, 448, 480, 496, 512, 528, 538, 570)
MAP = range(15610001, 15610881)
SCREEN = range(15620001, 15620193)
CHECK = range(15630001, 15630049)
FIT = range(15640001, 15640129)
SECOND = range(15650001, 15650257)
AUDIT = range(15660001, 15660041)
FINAL = range(15710001, 15710501)
WIDTH = 40
MOVES = ("MOVE_LEFT", "MOVE_RIGHT", "TURN_LEFT", "TURN_RIGHT", "MOVE_FORWARD",
         "MOVE_BACKWARD", "USE", "ATTACK", "SPEED", "wait")


def proposals(plan, at, count):
    """Local interventions keep the motor clock and can be composed."""
    rng = Random(145000+at)
    width = min(16, CHAMPION-at) if at < CHAMPION else 32
    old = plan[at:at+width]
    seen, candidates = {old}, []
    for k in range(100*count):
        if at >= CHAMPION:
            sweep = _recovery(rng, k)
            patch = tuple(_press(move, "USE") if j%2 else tuple(sorted(move))
                          for j, move in enumerate(sweep[:width]))
        else:
            moves = list(old)
            # Keep the champion's final attempt to use the exit.
            stop = min(width, CHAMPION-at-1)
            for j in range(1 + int(k >= 20 and k%2 == 0)):
                name = MOVES[k%len(MOVES)] if not j else rng.choice(MOVES)
                start = 0 if k < 10 else rng.randrange(min(6, stop))
                duration = 1 if k < 10 else rng.choice((1, 2, 3, 6, 9))
                for i in range(start, min(stop, start+duration)):
                    if name == "wait":
                        moves[i] = ()
                    elif name in moves[i]:
                        moves[i] = tuple(b for b in moves[i] if b != name)
                    else:
                        moves[i] = _press(moves[i], name)
            patch = tuple(moves)
        if patch not in seen:
            seen.add(patch)
            candidates.append(patch)
            if len(candidates) == count:
                return candidates
    raise RuntimeError("Could not generate distinct patches")


def baseline(arena, plan, seeds, policy=None):
    return arena.play([(seed, plan, True, policy) for seed in seeds])


def match(bases, changes):
    if len(bases) != len(changes):
        raise ValueError("Incomplete comparison")
    result = {}
    for early in (True, False):
        outcomes = dict(both=0, gained=0, lost=0, neither=0)
        for before, after in zip(bases, changes, strict=True):
            if before.seed != after.seed:
                raise RuntimeError("Changed comparison starts")
            b = before.by538 if early else before.status == "exit"
            a = after.by538 if early else after.status == "exit"
            outcomes["both" if b and a else "lost" if b else "gained" if a else "neither"] += 1
        result["by538" if early else "by634"] = dict(
            games=len(bases), base=outcomes["both"]+outcomes["lost"],
            player=outcomes["both"]+outcomes["gained"], **outcomes)
    return result


def quality(results):
    return tuple(results[h]["gained"]-results[h]["lost"] for h in ("by538", "by634"))


def alternatives(arena, plan, bases, at, patches):
    """Reuse outcomes only when the shared prefix ended before the fork."""
    live = [i for i, r in enumerate(bases) if r.steps > at]
    jobs = [(bases[i].seed, plan_with(plan, at, p), True, None)
            for p in patches for i in live]
    rows = iter(arena.play(jobs))
    results = []
    for _ in patches:
        group = list(bases)
        for i in live:
            group[i] = next(rows)
            pair(bases[i], group[i], at)
        results.append(group)
    return results


def prioritize(training, screening, at):
    """Rank known failed training starts by pre-action risk on a disjoint fit."""
    index = OFFSETS.index(at)
    def x(r):
        return context(r.trail[:index+1])
    rows = [(x(r), 0, (255*int(not r.by538),)) for r in training if r.steps > at]
    live = [r for r in screening if r.steps > at]
    if not rows or not live:
        return []
    model = Consequences.fit(rows)
    order = sorted(live, key=lambda r: -model.predict(x(r), 0)[0])
    missed = [r for r in order if not r.by538]
    won = [r for r in order if r.by538]
    return (missed[:8]+won[:2]) or order[:10]


def search(arena, plan, training, summary, save):
    screening = baseline(arena, plan, SCREEN)
    check = baseline(arena, plan, CHECK)
    patches = {}
    summary["search"] = {}
    for at in FORKS:
        sample = prioritize(training, screening, at)
        if not sample:
            continue
        candidates = proposals(plan, at, WIDTH*(2 if at == 496 else 1))
        rows = alternatives(arena, plan, sample, at, candidates)
        # Do not break a net tie against a patch that rescued more failed cases.
        scores = [match(sample, group) for group in rows]
        def rank(i):
            return quality(scores[i]), scores[i]["by634"]["gained"]
        winners = sorted(range(len(rows)), key=rank, reverse=True)[:2]
        finalists = [candidates[i] for i in winners]
        scores = [match(check, group)
                  for group in alternatives(arena, plan, check, at, finalists)]
        top = max(range(len(scores)), key=lambda i: quality(scores[i]))
        # This is only a candidate for further paired study. Any intervention
        # during play must also pass the local conditional-outcome test.
        patches[at] = finalists[top]
        summary["search"][str(at)] = dict(trials=len(sample)*len(candidates),
                                          starts=len(sample), proposals=len(candidates),
                                          check=scores[top])
        save(f"practice at {at}")
    return patches


def matrix(arena, plan, patches, seeds):
    refs = baseline(arena, plan, seeds)
    tables, comparisons = {}, {}
    for at, patch in patches.items():
        group, = alternatives(arena, plan, refs, at, [patch])
        tables[at] = [row for r, s in zip(refs, group, strict=True)
                      if r.steps > at for row in pair(r, s, at)]
        comparisons[at] = match(refs, group)
    return tables, comparisons


def after_switch(arena, player):
    """Collect counterfactuals on histories reached by the actual first policy."""
    games = baseline(arena, player.plan, SECOND, player)
    branches, jobs = [], []
    for at, patch in player.patches.items():
        used = 0
        for ref in games:
            if not ref.choices or ref.steps <= at:
                continue
            (previous, _), = ref.choices
            earlier = player.patches[previous]
            if previous+len(earlier) > at:
                continue
            plan = plan_with(player.plan, previous, earlier)
            jobs.append((ref.seed, plan_with(plan, at, patch), True, None))
            branches.append((at, ref))
            used += 1
            if used == 48:
                break
    tables = {}
    for (at, ref), alternative in zip(branches, arena.play(jobs), strict=True):
        tables.setdefault(at, []).extend(pair(ref, alternative, at))
    return tables, sum(bool(r.choices) for r in games)


def train(arena, plan, references, summary, save):
    training = baseline(arena, plan, MAP)
    wins = [r.trail for r in training if r.by538]
    places = Places.fit(references+wins[:64])
    summary["map"] = dict(places.stats(), harder_wins=len(wins), reference_paths=len(references))
    save("map")
    patches = search(arena, plan, training, summary, save)
    tables, scores = matrix(arena, plan, patches, FIT)
    best = max(scores, key=lambda a: quality(scores[a]), default=None)
    if best is None or quality(scores[best]) <= (0, 0):
        best = None
    summary["fixed_at"] = best
    summary["practice_pairs"] = {str(at): len(v)//2 for at, v in tables.items()}
    fixed = plan if best is None else plan_with(plan, best, patches[best])
    single = Planner(plan, places, patches, fit_banks(tables))
    save("first policy")
    second, switched = after_switch(arena, single)
    summary["second"] = dict(starts=len(SECOND), switched=switched,
                             pairs={str(k): len(v)//2 for k, v in second.items()})
    additional = fit_banks({k: v for k, v in second.items() if len(v) >= 8})
    multi = Planner(plan, places, patches, single.first, additional)
    save("second policy")
    return multi, fixed, tables


