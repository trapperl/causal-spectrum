"""E1M1 integer forecasts and a graph over views, without access to the engine."""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from random import Random

from .features import Encoder
from .atlas import Atlas
from .mapped import MappedNavigator
from .wayfinder import Wayfinder
from .experience import AdaptiveNavigator, Experience
from .navigation import Navigator, Route
from .stream import packets
from .tree import Tree


def keys(*buttons):
    return tuple(sorted(buttons))


GO = keys("MOVE_FORWARD")
FIRE = keys("ATTACK")
USE = keys("USE")
WALK_FIRE = keys(*GO, *FIRE)
WALK_USE = keys(*GO, *USE)
LEFT, RIGHT = keys("TURN_LEFT"), keys("TURN_RIGHT")
STRAFES = (keys("MOVE_LEFT"), keys("MOVE_RIGHT"))
MOVES = (GO, WALK_FIRE, WALK_USE, FIRE, USE, LEFT, RIGHT, *STRAFES,
         keys(*LEFT, *GO), keys(*RIGHT, *GO), keys("MOVE_BACKWARD"),
         keys("SPEED", *GO), keys("SELECT_NEXT_WEAPON"), ())
EXIT = "exit"


@dataclass(frozen=True)
class Step:
    row: tuple
    view: str
    action: tuple
    status: str
    motion: int
    onset: int


def view_key(encoder):
    return "".join(map(str, encoder.signature))


def decode(path, options):
    """Compute features in time order. Keep target sensors even for ablations."""
    reader = Encoder(**options)
    target = reader if options["audio"] and options["vision"] == "grid" else Encoder()
    steps, prev = [], ()
    for _, (rgb, pcm), action, status in packets(path):
        row = reader.push(rgb, pcm, prev)
        truth = row if target is reader else target.push(rgb, pcm, prev)
        steps.append(Step(row, view_key(reader), action, status,
                          int(sum(truth[20:30]) >= 4), int(truth[44] == 2)))
        prev = action
    return steps


def examples(steps):
    """Forecast next motion and sound rise plus discovery in the next 8 decisions.

    The last bit follows the recorded continuation. It is an exploration proxy,
    not a causal effect of the first action or an estimate of level completion.
    Drop right-censored targets rather than call an unavailable future a failure.
    """
    seen = set()
    for i, here in enumerate(steps[:-1]):
        seen.add(here.view)
        following = steps[i + 1:i + 9]
        novel = any(s.view not in seen for s in following)
        if steps[-1].status == "exit" and len(steps) - i <= 8:
            novel = True
        if not novel and len(following) < 8 and steps[-1].status in {"cut", "timeout", "ambiguous"}:
            continue
        nxt = following[0]
        yield here, nxt.motion + 2 * nxt.onset + 4 * int(novel)


def distances(edges):
    """Shortest observed transitions to a real exit. Never invent a success."""
    reverse = defaultdict(set)
    for (src, _), counts in edges.items():
        for dest in counts:
            reverse[dest].add(src)
    d = {EXIT: 0}
    q = deque([EXIT])
    while q:
        target = q.popleft()
        for src in sorted(reverse[target]):
            if src not in d:
                d[src] = 1 + d[target]
                q.append(src)
    return d


def slow_forecasts(episodes, ids):
    """Delayed targets from completed histories, grouped by view and first move.

    Success = at the specified horizon the *current* view was unknown at
    decision time, or the episode has already reached the exit. Censor cuts.
    Unlike the tree's novelty bit this penalizes returning to a familiar room.
    """
    tables = {}
    for ep in episodes:
        first = {}
        for i, step in enumerate(ep):
            first.setdefault(step.view, i)
        for i, step in enumerate(ep):
            if step.action not in ids:
                continue
            for offset, h in ((0, 8), (2, 24)):
                if i + h < len(ep):
                    good = first[ep[i + h].view] > i
                elif ep[-1].status in {"exit", "death"}:
                    good = ep[-1].status == EXIT
                else:
                    continue
                stats = tables.setdefault((step.view, ids[step.action]), [0, 0, 0, 0])
                stats[offset] += int(good)
                stats[offset + 1] += 1
    return tables


class Model:
    def __init__(self, tree, actions, edges, options, stats, slow, route=None, lessons=None,
                 atlas=None, guide=None):
        self.tree, self.actions, self.edges = tree, actions, edges
        self.options, self.stats = options, stats
        self.ids = {a: i for i, a in enumerate(actions)}
        self.distance = distances(edges)
        self.slow = slow
        self.route = route
        self.lessons = lessons
        self.atlas = atlas
        self.guide = guide

    @classmethod
    def fit(cls, episodes, options, merge=False):
        # Reserve the fixed exploration menu. Keep common human combinations
        # exactly as observed, without labeling rare combinations as another move.
        freq = Counter(s.action for ep in episodes for s in ep)
        actions = list(MOVES)
        for action in sorted(freq, key=lambda a: (-freq[a], a)):
            if action not in actions and len(actions) < 64:
                actions.append(action)
        ids = {a: i for i, a in enumerate(actions)}
        rows, actual, targets = [], [], []
        edges = defaultdict(Counter)
        for ep in episodes:
            for step, bits in examples(ep):
                if step.action in ids:
                    rows.append(step.row)
                    actual.append(ids[step.action])
                    targets.append(bits)
            for i, step in enumerate(ep):
                if step.action not in ids:
                    continue
                if i + 1 < len(ep):
                    dest = ep[i + 1].view
                elif step.status == EXIT:
                    dest = EXIT
                else:
                    continue
                edges[step.view, ids[step.action]][dest] += 1
        if not rows:
            raise ValueError("Need longer training recordings with observable outcomes")
        tree = Tree.fit(rows, actual, targets, merge=merge)
        stats = dict(examples=len(rows), decisions=sum(freq.values()), episodes=len(episodes),
                     exits=sum(ep[-1].status == EXIT for ep in episodes),
                     dropped_actions=sum(n for a, n in freq.items() if a not in ids),
                     nodes=len(tree.nodes), merges=tree.merges)
        slow = slow_forecasts(episodes, ids) if options["slow"] else {}
        return cls(tree, actions, dict(edges), dict(options), stats, slow)

    def to_dict(self):
        data = dict(format="hangar-1", tree=self.tree.to_dict(), actions=self.actions,
                    slow=[[s, a, v] for (s, a), v in sorted(self.slow.items())],
                    edges=[[s, a, dict(c)] for (s, a), c in sorted(self.edges.items())],
                    options=self.options, stats=self.stats)
        if self.route is not None:
            data.update(format="hangar-2", route=self.route.to_dict())
        if self.lessons is not None:
            if self.route is None:
                raise ValueError("Experience needs a reference route")
            data.update(format="hangar-3", lessons=self.lessons.to_dict())
        if self.atlas is not None:
            if self.lessons is None:
                raise ValueError("Spatial memory requires a trained player")
            data.update(format="hangar-4", atlas=self.atlas.to_dict())
        if self.guide is not None:
            if self.atlas is None:
                raise ValueError("Guide needs spatial training")
            data.update(format="hangar-5", guide=self.guide.to_dict())
        return data

    @classmethod
    def from_dict(cls, data):
        if data["format"] not in ("hangar-1", "hangar-2", "hangar-3", "hangar-4", "hangar-5"):
            raise ValueError("Unsupported checkpoint")
        guide = None
        if data["format"] == "hangar-5":
            from .guide143 import Guide
            guide = Guide(**data["guide"])
        return cls(Tree.from_dict(data["tree"]), [tuple(a) for a in data["actions"]],
                   {(s, a): Counter(c) for s, a, c in data["edges"]},
                   data["options"], data["stats"],
                   {(s, a): v for s, a, v in data["slow"]},
                   Route(**data["route"]) if data["format"] != "hangar-1" else None,
                   Experience(**data["lessons"]) if data["format"] in ("hangar-3", "hangar-4", "hangar-5") else None,
                   Atlas(**data["atlas"]) if data["format"] in ("hangar-4", "hangar-5") else None,
                   guide)


def bit_count(hist, bit):
    return sum(n for k, n in enumerate(hist) if k & bit)


def assess(model, episodes):
    """Offline forecasts on whole unseen episodes. Missing actions count separately."""
    seen = correct = previous = supported = matched = 0
    hits, persistence, shuffled = [0] * 3, [0] * 3, [0] * 3
    for ep in episodes:
        prior = {id(step): ep[i - 1].action if i else () for i, step in enumerate(ep)}
        records = list(examples(ep))
        # Negative control only. Never supplied to a live player or fitted model.
        alternate = [s.action for s, _ in records]
        Random(13977).shuffle(alternate)
        for (step, truth), other in zip(records, alternate):
            seen += 1
            counts = model.tree.predict(step.row)
            chosen = max(counts, key=lambda a: (sum(counts[a]), -a))
            correct += model.actions[chosen] == step.action
            previous += prior[id(step)] == step.action
            real = counts.get(model.ids.get(step.action))
            fake = counts.get(model.ids.get(other))
            if real is None:
                continue
            supported += 1
            if fake is None or other == step.action:
                continue
            matched += 1
            for j, bit in enumerate((1, 2, 4)):
                actual = bool(truth & bit)
                hits[j] += (2 * bit_count(real, bit) > sum(real)) == actual
                shuffled[j] += (2 * bit_count(fake, bit) > sum(fake)) == actual
                persistence[j] += not actual
    return dict(rows=seen, correct_actions=correct, repeat_previous=previous,
                supported=supported, matched_different_action=matched, correct=hits,
                shuffled_correct=shuffled, always_no_event_correct=persistence)


class Controller:
    """One independent closed loop per episode. No mutable weights at evaluation."""

    def __init__(self, model, options, seed, mode="model"):
        self.model, self.mode = model, mode
        self.encoder = Encoder(**options)
        self.navigator = None
        if (mode == "model" and model is not None and model.route is not None
                and self.encoder.slow and self.encoder.vision == "grid"):
            if model.guide is not None:
                self.navigator = Wayfinder(model.route, model.lessons, model.guide)
            elif model.atlas is not None:
                self.navigator = MappedNavigator(model.route, model.lessons, model.atlas)
            else:
                self.navigator = (Navigator(model.route) if model.lessons is None
                                  else AdaptiveNavigator(model.route, model.lessons))
        self.rng = Random(seed)
        self.visits, self.attempts = Counter(), Counter()
        self.stuck = self.index = 0
        self.queue = deque()
        self.goal = None
        self.source = None
        self.previous = ()

    def observe(self, obs, previous):
        if self.navigator is not None:
            self.navigator.observe(obs[0], previous)
        row = self.encoder.push(*obs, previous)
        self.last_row = row
        if isinstance(self.navigator, (AdaptiveNavigator, Wayfinder)):
            self.navigator.sense(obs[0], row)
        view = view_key(self.encoder)
        self.previous = previous
        self.visits[view] += 1
        if self.source is not None:
            self.attempts[self.source, previous] += 1
        self.source = view
        moving = "MOVE_FORWARD" in previous
        self.stuck = self.stuck + 1 if moving and sum(row[20:30]) <= 2 else 0
        self.index += 1
        return row, view

    def probe(self):
        # Generic correlated exploration. No map-specific turn counts or landmarks.
        if self.stuck >= 3:
            turn = self.rng.choice((LEFT, RIGHT))
            self.queue = deque([USE, (), GO, GO] if self.rng.randrange(2) else
                               [turn] * self.rng.randint(2, 7) + [GO] * 5)
        if not self.queue:
            turn = self.rng.choice((LEFT, RIGHT))
            move = self.rng.choice((GO, GO, GO, WALK_FIRE, WALK_USE, turn,
                                    keys(*turn, *GO), *STRAFES, FIRE, USE))
            length = self.rng.randint(2, 5) if move != GO else self.rng.randint(4, 12)
            self.queue.extend([move] * length)
            if move != GO:
                self.queue.extend([GO] * self.rng.randint(2, 7))
        return self.queue.popleft()

    def choose(self, obs, previous):
        row, view = self.observe(obs, previous)
        if self.mode == "probe" or self.model is None:
            action = self.probe()
            return action, {"policy": "probe"}
        if self.mode == "practice":
            if self.queue or self.rng.randrange(8) == 0:
                return self.probe(), {"policy": "probe"}
        model = self.model
        counts, node, fallback = model.tree.predict_with_trace(row)
        if self.mode == "imitate":
            a = max(counts, key=lambda i: (sum(counts[i]), -i))
            return model.actions[a], dict(policy="imitate", node=node)
        # Each action has its own conditional histogram. The landmark graph
        # supplies supported one-step alternatives even when the leaf is sparse.
        # With sequence memory, the old coarse graph can suggest exploration
        # but cannot grant a second exit bonus to a rejected route link.
        distance = model.distance.get(view) if self.navigator is None else None
        candidates = set(counts)
        if self.encoder.slow:
            candidates.update(i for i in range(len(model.actions)) if (view, i) in model.edges)
        ranked = []
        for i in sorted(candidates):
            action = model.actions[i]
            hist = counts.get(i, (0,) * 8)
            n = sum(hist)
            motion, onset, novelty = (bit_count(hist, b) for b in (1, 2, 4))
            # Small integer priors encourage translation instead of spinning.
            score = (128 * motion + 256 * novelty) // (n + 2)
            score += 96 * int("MOVE_FORWARD" in action)
            score += 18 * int(action == previous)
            score -= 72 * int(not action)
            route, rare = 0, 0
            delayed = [0, 0, 0, 0]
            if self.encoder.slow:
                links = model.edges.get((view, i), {})
                total = sum(links.values())
                for dest, mass in links.items():
                    if distance is not None and model.distance.get(dest, distance) < distance:
                        route += mass
                    if dest != view and not self.visits[dest]:
                        rare += mass
                score += (1024 * route + 192 * rare) // max(total, 1)
                delayed = model.slow.get((view, i), delayed)
                a, n8, b, n24 = delayed
                score += 96 * a // (n8 + 2) + 128 * b // (n24 + 2)
                score -= 32 * min(self.attempts[view, action], 12)
                if self.goal == action and self.index % 8:
                    score += 24
            if self.stuck >= 2:
                score += 320 * int("USE" in action)
                score -= 240 * int("MOVE_FORWARD" in action)
            ranked.append(dict(id=i, score=score, n=n, motion=motion, onset=onset,
                               novelty=novelty, toward_exit=route, new8=delayed[0],
                               trials8=delayed[1], new24=delayed[2], trials24=delayed[3]))
        ranked.sort(key=lambda r: (-r["score"], r["id"]))
        best = ranked[0]
        action = model.actions[best["id"]]
        policy = "forecast"
        if self.encoder.slow and (self.index % 8 == 1 or self.stuck >= 2):
            self.goal = action
        if self.navigator is not None:
            repeated = self.visits[view] > 12 and self.attempts[view, action] >= 5
            action, trace = self.navigator.choose(action, repeated, self.rng)
            trace.update(view=view, cue=self.encoder.cue)
            if trace["policy"] == "forecast":
                trace.update(node=node, backed_off=fallback, top=ranked[:2])
            return action, trace
        if self.stuck >= 3 or (self.encoder.slow and self.visits[view] > 12 and
                               self.attempts[view, action] >= 5 and not best["toward_exit"]):
            action, policy = self.probe(), "recovery"
        return action, dict(policy=policy, view=view, node=node, backed_off=fallback,
                            cue=self.encoder.cue, distance=distance, top=ranked[:2])


def caption(action, trace):
    name = " + ".join(action) or "WAIT"
    if trace["policy"] == "reference":
        if trace.get("gate"):
            return f"Keeping the demonstrated controls at the branch. {name}."
        return f"Following the demonstration. {name}."
    if trace["policy"] == "rejoin":
        return f"Recovered the route near decision {trace['route_step']+1}. {name}."
    if trace.get("gate") and trace["policy"] == "intervention":
        return f"Changing course after paired practice. {name}."
    if trace.get("navigation") == "orient":
        return f"Correcting my starting direction. {name}."
    if trace.get("navigation") == "projection":
        return f"Steering toward the next estimated crossing. {name}."
    if trace.get("navigation") == "escape":
        return f"Breaking out of a repeated area. {name}."
    if trace["policy"] == "intervention" and "gain" not in trace:
        return f"Completing the tested change. {name}."
    if trace["policy"] == "winning_path":
        return f"Following a successful practice route. {name}."
    if trace["policy"] == "waypoint":
        return f"Heading back toward landmark {trace['spatial']['goal']}. {name}."
    if trace["policy"] == "intervention":
        return f"Trying {name}. This change helped in paired practice (score {trace['gain']})."
    if trace["policy"] == "survival":
        return f"Switching to {name}. Lower near-death rate in similar situations."
    if trace["policy"] == "experience":
        return f"This view resembles a successful practice game. {name}."
    if trace["policy"] == "route":
        evidence = ("Expected view confirmed" if trace["prediction"] == "hit"
                    else "Matched a recorded view")
        return f"{evidence} at step {trace['route_step'] + 1}. {name}."
    if trace["policy"] == "recovery" and "remaining" in trace:
        return f"Recovering after {trace['reason']}. {name}. {trace['remaining']} more moves."
    if trace["policy"] != "forecast":
        return f"{trace['policy']}: {name}"
    best = trace["top"][0]
    goal = "Follow a recorded exit route." if best["toward_exit"] else "Explore."
    cue = trace["cue"]
    forecast = (f"Motion in {best['motion']}/{best['n']} matching samples."
                if best["n"] else "Only the view graph supports this move.")
    return f"{goal} {cue} {name}. {forecast}".replace("  ", " ")
