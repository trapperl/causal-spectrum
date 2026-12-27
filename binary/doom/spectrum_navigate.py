"""Free E1M1 navigation from selected local observations, with no route clock."""

import argparse
from collections import Counter, defaultdict, deque
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from binary.effect_rows import EffectTable
from . import import_stream, record, stream
from .engine import Engine, VERSION
from .landmarks144 import sample


def view(x):
    """Small, lossy sensor alphabet. Detailed samples remain available for localization."""
    return (sum(x[:32])//1024, max(x[35:37])//60, x[37]//16,
            *(int(sum(x[j:j+4]) > sum(x[j+4:j+8])) for j in range(0, 32, 8)))


def history(now, previous, last, temporal):
    return (view(now), view(previous) if previous else (), last) if temporal else (view(now),)


def result(now, after, status):
    if status != "playing":
        return (status, (), 0)
    moved = sum(abs(x-y) for x, y in zip(now[:32], after[:32])) >= 64
    return (status, view(after), int(moved))


def read(source, wad, skill, reserved):
    """Import one native recording, keeping just observations, controls and outcomes."""
    source = Path(source)
    with TemporaryDirectory() as tmp:
        if source.suffix in (".stream", ".outcome"):
            path = Path(tmp)/"local.av.gz"
            import_stream.convert(source.with_suffix(".stream"), path, wad)
        elif source.name.endswith(".av.gz"):
            path = source
        else:
            raise ValueError("Select a .stream, .outcome or .av.gz recording")
        info = stream.header(path)
        recorded_skill = info.get("skill", info.get("options", {}).get("skill"))
        if (info.get("wad_sha256") != wad or type(info.get("seed")) is not int
                or info["seed"] in reserved or recorded_skill not in (None, skill)):
            raise ValueError("Wrong IWAD or skill, missing seed, or overlap with test seeds")
        rows = []
        for _, obs, buttons, status in stream.packets(path):
            if (len(set(buttons)) != len(buttons) or status == "ambiguous"
                    or not set(buttons).issubset(import_stream._BUTTONS)):
                raise ValueError("Bad controls or ambiguous terminal event")
            rows.append((sample(obs), tuple(sorted(buttons)), status))
        return rows, recorded_skill is None


class Dynamics:
    """Finite one-step signatures. Never substitute across different action menus."""
    def __init__(self, episodes, temporal=True):
        self.temporal = temporal
        data, templates = defaultdict(list), set()
        for rows in episodes:
            previous, last = None, ()
            for i, (now, a, status) in enumerate(rows):
                h = history(now, previous, last, temporal)
                if (status == "playing") != (i+1 < len(rows)):
                    raise ValueError("Broken episode boundary")
                after = rows[i+1][0] if i+1 < len(rows) else None
                data[h].append((a, result(now, after, status)))
                templates.add((h, now+(previous or now) if temporal else now))
                previous, last = now, a
        if not data:
            raise ValueError("No observations")
        self.menus, tables = {}, {}
        for h, records in data.items():
            menu = self.menus[h] = tuple(sorted({a for a, _ in records}))
            if menu not in tables:
                tables[menu] = EffectTable(menu)
            for a, outcome in records:
                tables[menu].add(h, a, outcome)
        self.tables = {m: t.freeze() for m, t in tables.items()}
        self.members = defaultdict(list)
        for h in sorted(data):
            self.members[self.group(h)].append(h)
        # Sorted, deduplicated sensor vectors discard the episode and demonstration order.
        self.keys, vectors = zip(*sorted(templates))
        self.bank = np.asarray(vectors, dtype=np.int16)
        self.distance = self._exit_map()
        self.scores = {}
        for (menu, _), group in self.members.items():
            for a in menu:
                shared = self._predict(group[0], a, True)
                for h in group:
                    self.scores[h, a, True] = shared
                    self.scores[h, a, False] = self._predict(h, a, False)

    def group(self, h):
        menu = self.menus[h]
        return menu, self.tables[menu].label(h)

    def row(self, h, a):
        return self.tables[self.menus[h]].row(h, a)

    def successor(self, h, a, next_view):
        return (next_view, h[0], a) if self.temporal else (next_view,)

    def _exit_map(self):
        # Optimistic graph distance. Each edge must have been observed at least once.
        incoming, distance = defaultdict(set), {}
        for h, menu in self.menus.items():
            for a in menu:
                for (status, destination, _), _ in self.row(h, a):
                    if status == "exit":
                        distance[h] = 1
                    elif status == "playing":
                        incoming[self.successor(h, a, destination)].add(h)
        queue = deque(distance)
        while queue:
            current = queue.popleft()
            for origin in incoming[current]:
                if origin not in distance:
                    distance[origin] = distance[current]+1
                    queue.append(origin)
        return distance

    def _predict(self, h, a, grouped):
        # Same one-step effects can lead to different longer histories. Test the
        # transfer of continuation value separately from immediate equivalence.
        members = self.members[self.group(h)] if grouped else [h]
        total = count = 0
        for member in members:
            for (status, dest, motion), n in self.row(member, a):
                if status == "playing":
                    successor = self.successor(member, a, dest)
                    d = self.distance.get(successor)
                    value = (512//(1+d) if d else -64) + 8*motion
                else:
                    value = {"exit": 1024, "death": -1024, "timeout": -64, "cut": 0}[status]
                total += n*value
                count += n
        return total//count

    def nearby(self, now, previous, last):
        x = now+(previous or now) if self.temporal else now
        error = np.abs(self.bank - np.asarray(x, dtype=np.int16))
        distance = error[:, :40].sum(axis=1, dtype=np.int64)
        if self.temporal:
            distance = (2*distance + error[:, 40:].sum(axis=1, dtype=np.int64))//120
        else:
            distance = distance//40
        # Proximity locates candidate histories. It never establishes equivalence.
        costs = {}
        for i in np.flatnonzero(distance <= min(24, int(distance.min())+10)):
            h = self.keys[i]
            cost = int(distance[i])+4*int(self.temporal and h[2] != last)
            costs[h] = min(cost, costs.get(h, cost))
        return costs

    def audit(self):
        witnesses, observed = [], {}
        for h, menu in sorted(self.menus.items()):
            for a in menu:
                other = observed.setdefault((h[0], a), h)
                if self.row(h, a) != self.row(other, a):
                    witnesses.append((other, h, a, self.row(other, a), self.row(h, a)))
        return dict(histories=len(self.menus), classes=len(self.members),
                    menus=len(self.tables), reach_exit=len(self.distance),
                    singleton_action_histories=sum(len(m) == 1 for m in self.menus.values()),
                    multi_action_merges=sum(len(g)-1 for (m, _), g in self.members.items()
                                            if len(m) > 1),
                    past_witnesses=len(witnesses), witness_examples=witnesses[:3],
                    changed_values=sum(v != self.scores[h, a, False]
                                       for (h, a, grouped), v in self.scores.items() if grouped))


class Navigator:
    """One session. The only live input is the current camera and completed stereo."""
    def __init__(self, dynamics, grouped=True):
        self.model, self.grouped = dynamics, grouped
        self.previous, self.last, self.expected = None, (), ()
        self.recent = deque(maxlen=16)

    def choose(self, obs):
        return self.decide(sample(obs))

    def decide(self, now):
        d = self.model
        unexpected = False
        if self.previous is not None:
            observed = result(self.previous, now, "playing")
            unexpected = observed not in self.expected
            self.recent.append((view(self.previous), self.last, unexpected, not observed[2]))
        failed, visits = Counter(), Counter()
        for old, a, miss, still in self.recent:
            if old == view(now):
                visits[a] += 1
                failed[a] += int(miss or still)
        barred = {a for a in visits if failed[a] >= 3 or visits[a] >= 10}
        nearby = d.nearby(now, self.previous, self.last)
        candidates = [(h, a) for h in nearby for a in d.menus[h] if a not in barred
                      and any(y[0] != "death" for y, _ in d.row(h, a))]
        info = dict(unexpected=unexpected, vetoes=len(barred),
                    known=history(now, self.previous, self.last, d.temporal) in d.menus)
        if not candidates:
            return None, dict(info, reason="no_safe_option" if nearby else "unlocalized")

        def rank(pair, grouped):
            h, a = pair
            return (d.scores[h, a, grouped] - 16*nearby[h] - 24*failed[a],
                    -nearby[h], d.tables[d.menus[h]].support(h, a), a, h)

        h, a = max(candidates, key=lambda p: rank(p, self.grouped))
        _, separate = max(candidates, key=lambda p: rank(p, False))
        self.previous, self.last = now, a
        self.expected = tuple(y for y, _ in d.row(h, a))
        return a, dict(info, reason="selected", action=a, proximity=nearby[h],
                       members=len(d.members[d.group(h)]), changed=a != separate,
                       forecast=d.row(h, a), value=d.scores[h, a, self.grouped])


def play(engine, seed, cap, player):
    obs, status, trace, issued = engine.reset(seed), "cut", [], 0
    for _ in range(cap):
        action, event = player.choose(obs)
        trace.append(event)
        if action is None:
            status = "abstained"
            break
        obs, actual, status = engine.step(action)
        if tuple(sorted(actual)) != action or status == "ambiguous":
            raise RuntimeError("Engine action mismatch or ambiguous terminal event")
        issued += 1
        if status != "playing":
            break
    if status == "playing":
        status = "cut"
    return dict(seed=seed, status=status, issued=issued, veto_steps=sum(bool(t["vetoes"]) for t in trace),
                surprised=sum(t["unexpected"] for t in trace), unknown=sum(not t["known"] for t in trace),
                changes=sum(t.get("changed", False) for t in trace)), trace


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--iwad", type=Path, required=True)
    p.add_argument("--demo", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--skill", type=int, choices=range(1, 6), default=1)
    p.add_argument("--games", type=int, default=4)
    p.add_argument("--cap", type=int, default=5250)
    p.add_argument("--fit-only", action="store_true")
    args = p.parse_args()
    if not 1 <= args.games <= 128 or not 1 <= args.cap <= 5250:
        p.error("Expected 1 to 128 games per arm and a cap between 1 and 5250")
    name, wad = record.identify(args.iwad)
    if not name:
        p.error("Select a recognized original Doom IWAD")
    seeds = range(15840001, 15840001+args.games)
    inputs = [read(path, wad, args.skill, seeds) for path in args.demo]
    episodes = [r for r, _ in inputs]
    if len(set(map(tuple, episodes))) != len(episodes):
        p.error("Duplicate recording")
    full, instant = Dynamics(episodes), Dynamics(episodes, temporal=False)
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(complete=False, game=name, map="E1M1", skill=args.skill, vizdoom=VERSION,
                  training_decisions=sum(map(len, episodes)), inputs_without_skill=sum(x for _, x in inputs),
                  endings=Counter(r[-1][2] for r in episodes), temporal=full.audit(),
                  current_only=instant.audit(), fit_only=args.fit_only, cap=args.cap, trials={})
    stream.save(args.out/"summary.json", report)
    if not args.fit_only:
        with Engine(args.iwad, skill=args.skill) as engine:
            for seed in seeds:
                for label, d, grouped in (("grouped", full, True), ("separate", full, False),
                                          ("current", instant, True)):
                    result_row, trace = play(engine, seed, args.cap, Navigator(d, grouped))
                    stream.save(args.out/f"{label}-{seed}.json", trace)
                    report["trials"].setdefault(label, []).append(result_row)
                    stream.save(args.out/"summary.json", report)
    report.update(complete=True, exits={k: sum(row["status"] == "exit" for row in v)
                                        for k, v in report["trials"].items()})
    stream.save(args.out/"summary.json", report)
    print(stream.encode(report))


if __name__ == "__main__":
    main()
