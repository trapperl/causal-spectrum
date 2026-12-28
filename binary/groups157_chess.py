"""157B. Integer observations, exact substitution and one held-out spelling.

All public vectors are packed little-endian integers. The referee and issuer
are evaluator-only. An observation is a sorted tuple of (value, multiplicity)
pairs, never a list in branch order. Byte counts use compact ASCII JSON.
"""

from collections import Counter
from pathlib import Path
from random import Random
from subprocess import run
from tempfile import TemporaryDirectory
import json

if __package__:
    from .groups157_meter import bisect_change
else:
    from groups157_meter import bisect_change

WIDTH = 128
BUDGET = 69


def _check(ok, detail):
    if not ok:
        raise RuntimeError(("invalid 157B implementation", detail))


def _size(obj):
    return len(json.dumps(obj, separators=(",", ":"), sort_keys=True).encode("ascii"))


def prepare():
    """Build the legal referee once. Its eight answers and reply lists are audit data."""
    here = Path(__file__).resolve().parent
    with TemporaryDirectory(dir=here.parent / "runs") as tmp:
        exe = Path(tmp) / "referee"
        run(["g++", "-std=c++17", "-O1", "-pthread", str(here / "groups157_referee.cpp"),
             "-o", str(exe)], check=True)
        lines = run([str(exe)], text=True, capture_output=True, check=True).stdout.splitlines()
    table = []
    for i, line in enumerate(lines):
        w, h, move, c, t, n, *replies = map(int, line.split())
        d = i % 2
        dest = 46 + 8*d
        _check((w, h, move) == (i//4, (i//2) % 2, 30 + 64*dest), line)
        _check(0 < n == len(replies) == len(set(replies)), line)
        _check(t == sum(r >> 6 == dest for r in replies), line)
        # Audit only. Labels come from the legal generator.
        _check((c, t) == (d ^ h, d ^ w), line)
        table.append(dict(w=w, h=h, move=move, check=c, take=t, replies=replies))
    _check(len(table) == 8, "expected eight legal branches")
    return table


def _pick(x, addresses):
    return sum(((x >> j) & 1) << i for i, j in enumerate(addresses))


def _put(x, addresses, value):
    for i, j in enumerate(addresses):
        x = (x & ~(1 << j)) | (((value >> i) & 1) << j)
    return x


def _bag(values):
    return tuple(sorted(Counter(values).items()))


def _project(bag, fields):
    counts = Counter()
    for z, n in bag:
        counts[_pick(z, fields)] += n
    return tuple(sorted(counts.items()))


def _same(a, b):
    """Normalized equality. Missing rows are never certified."""
    na, nb = sum(n for _, n in a), sum(n for _, n in b)
    return (na > 0 and nb > 0 and len(a) == len(b)
            and all(i == j and m*nb == n*na for (i, m), (j, n) in zip(a, b)))


class _World:
    """Only the evaluator has access to this immutable fixture and its answers."""

    def __init__(self, d, rng, referee):
        self.d, self.referee = d, referee
        self.inputs = tuple(rng.sample(range(d), 2))
        self.fields = tuple(rng.sample(range(WIDTH), 2))
        self.first_flip = rng.getrandbits(2)
        self.second_flip = rng.getrandbits(2)
        decoys = [0]*16
        for j in range(WIDTH):
            if j not in self.fields:
                order = list(range(16))
                rng.shuffle(order)
                for u in order[:8]:
                    decoys[u] |= 1 << j
        self.decoys = tuple(decoys)

    def branch(self, x, move):
        wh = _pick(x, self.inputs) ^ self.first_flip
        return self.referee[4*(wh & 1) + 2*(wh >> 1) + move]

    def outcome(self, x, move):
        entry = self.branch(x, move)
        return _put(0, self.fields, (entry["check"] + 2*entry["take"]) ^ self.second_flip)

    def display(self, x, move):
        moves = (0, 1) if move is None else (move,)
        return _bag(self.outcome(x, a) | decoy for a in moves for decoy in self.decoys)

    def menu(self, x):
        return [a for a in range(2) if self.branch(x, a)["check"] and not self.branch(x, a)["take"]]


class _Issuer:
    """Separate cache and read audit for each arm. No query result crosses arms."""

    def __init__(self, world, trace=False):
        self.world = world
        self.cache, self.costs = {}, {}
        self.settings, self.replay = [], [] if trace else None

    def read(self, x, move=None, phase="discovery"):
        _check(0 <= x < 1 << self.world.d and move in (None, 0, 1), (x, move))
        key = (x, move)
        m = self.costs.setdefault(phase, dict(logical=0, distinct=0, branches=0, records=0, repeated=0))
        m["logical"] += 1
        if phase == "discovery":
            self.settings.append(x)
            _check(len(self.settings) <= BUDGET, "bag budget")
        hit = key in self.cache
        if hit:
            m["repeated"] += 1
        else:
            branches = 2 if move is None else 1
            m["distinct"] += 1
            m["branches"] += branches
            m["records"] += 16 * branches
            self.cache[key] = self.world.display(x, move)
        if self.replay is not None:
            self.replay.append((phase, x, move, int(hit)))
        return self.cache[key]


# -------- Learner. No world, referee, hidden addresses, meanings or evaluator RNG. --------

class _Limit(Exception):
    pass


def _find(d, base, rng, observe, steps=None):
    """Do not stop after any particular number of isolated input switches."""
    calls = 0

    def read(x):
        nonlocal calls
        if calls >= BUDGET:
            raise _Limit
        calls += 1
        return observe(x)

    reference = read(base)
    evidence = []
    mask = (1 << d) - 1
    try:
        while True:
            for _ in range(16):
                other = base ^ (rng.getrandbits(d) & mask)
                value = read(other)
                if value != reference:
                    break
            else:
                return evidence, "sixteen_equal"
            left, right, a, b = bisect_change(read, base, other, reference, value, steps)
            bit = left ^ right
            _check(bit > 0 and bit & (bit-1) == 0 and mask & bit and a != b, "split witness")
            evidence.append((bit.bit_length()-1, left, right, a, b))
            mask ^= bit
    except _Limit:
        return evidence, "budget"


def _question(left, right, trace=None):
    """Isolate one distinguishing event, then remove dispensable fields."""
    n = sum(v for _, v in left)
    m = sum(v for _, v in right)
    _check(n and m and not _same(left, right), "question requires unequal rows")
    diff = Counter({x: m*v for x, v in left})
    diff.subtract({x: n*v for x, v in right})
    diff = {x: v for x, v in diff.items() if v}
    used = []
    while not sum(diff.values()):
        pivot = next(iter(diff))
        changed = 0
        for x in diff:
            changed |= x ^ pivot
        _check(changed, "nonempty signed contrast vanished")
        bit = changed & -changed
        ones = sum(bool(x & bit) for x in diff)
        value = int(2 * ones < len(diff))  # prefer zero on ties
        j = bit.bit_length()-1
        used.append(j)
        before = len(diff)
        diff = {x: v for x, v in diff.items() if int(bool(x & bit)) == value}
        if trace is not None:
            trace.append(dict(field=j, value=value, before=before, kept=len(diff),
                              signed_total=sum(diff.values())))
    for j in tuple(used):
        trial = [i for i in used if i != j]
        if not _same(_project(left, trial), _project(right, trial)):
            used = trial
    return tuple(sorted(used))


def _classes(rows, parents=None):
    """Intern normalized rows or lists of move-conditioned rows. Check every pair."""
    if parents is None:
        parents = [0]*len(rows)
    ids, representatives, reverse = [], [], []

    def agrees(i, j):
        return (parents[i] == parents[j] and len(rows[i]) == len(rows[j]) and
                all(_same(a, b) for a, b in zip(rows[i], rows[j])))

    for i in range(len(rows)):
        for g, j in enumerate(representatives):
            if agrees(i, j):
                break
        else:
            g = len(representatives)
            representatives.append(i)
            reverse.append([])
        reverse[g].append(i)
        ids.append(g)
    for i in range(len(rows)):
        for j in range(i+1):
            _check((ids[i] == ids[j]) == agrees(i, j), ("substitution", i, j, rows[i], rows[j]))
    return ids, reverse, [rows[i] for i in representatives]


def _unary(train, target, width):
    """Fit constant and both possible one-input lookups for each output."""
    y = 0
    for j in range(width):
        answers = set()
        for mask in (0, 1, 2):
            table = {}
            for spelling, row in train:
                for value, _n in row:
                    table.setdefault(spelling & mask, set()).add((value >> j) & 1)
            if all(len(v) == 1 for v in table.values()):
                answers.update(table.get(target & mask, {0, 1}))
        if len(answers) != 1:
            return None
        y |= next(iter(answers)) << j
    return y


def _marginals(row):
    n = sum(k for _, k in row)
    return tuple((sum(k for v, k in row if (v >> j) & 1), n) for j in range(WIDTH))


def _product(row, fields):
    """Product of marginal counts including its full denominator, not a random shuffle."""
    factors = _marginals(row)
    cells = [(0, 1)]
    for i, j in enumerate(fields):
        ones, total = factors[j]
        cells = [(z | (b << i), n*k) for z, n in cells
                 for b, k in enumerate((total-ones, ones)) if k]
    return tuple(sorted(cells))


def _guess(trained, unseen, width):
    return [_unary([(key, moves[a]) for key, moves in trained.items()], unseen, width)
            for a in range(2)]


def _stale(trained, ids, spellings):
    """Learn one fixed majority answer per old role and move from the six labels."""
    counts = {}
    for key, moves in trained.items():
        g = ids[spellings.index(key)]
        rows = counts.setdefault(g, [Counter(), Counter()])
        for a, row in enumerate(moves):
            rows[a].update(dict(row))
    return {g: [min(row, key=lambda v: (-row[v], v)) for row in pair]
            for g, pair in counts.items()}


# -------- Evaluator. Never repair a proposed address set. --------

def _schedule(base, inputs, fresh):
    """R3. Redraw *all* bits for each board, then set only discovered bits."""
    ref = _pick(base, inputs)
    spellings = [ref ^ k for k in range(4)]
    return spellings, [_put(x, inputs, k) for x, k in zip(fresh, spellings)]


def _reveal(issuer, world, inputs, fields, base, fresh, mode, ids=None, trace=None):
    """No feedback between first commitment and the release of both final labels."""
    spellings, settings = _schedule(base, inputs, fresh)

    def observe(x, move, phase):
        return _project(issuer.read(x, move, phase), fields)

    rows = [[observe(x, move, "labeled_train") for move in range(2)] for x in settings[:3]]
    trained = dict(zip(spellings[:3], rows))
    if mode == "lookup":
        # A complete action-indexed table for the three observed boards.
        pred = [trained.get(spellings[3], [None, None])[a] for a in range(2)]
        model = trained
    elif mode == "stale":
        model = _stale(trained, ids, spellings)
        pred = model.get(ids[3], [None, None])
    else:
        model = trained
        pred = _guess(trained, spellings[3], len(fields))
    commitment = tuple(pred)
    # Evaluator-only grading, both answers committed. Truth is not yet released.
    scoring = [observe(settings[3], a, "scoring_only") for a in range(2)]
    correct = sum(v is not None and _same(((v, 1),), row) for v, row in zip(commitment, scoring))
    abstain = commitment.count(None)
    result = dict(heldout=correct, abstentions=abstain, incorrect=2-correct-abstain,
                  predictions=commitment, heldout_bytes=_size([inputs, fields, model]))
    if mode in ("lookup", "oracle"):
        return result

    final = [observe(settings[3], a, "release") for a in range(2)]
    _check(final == scoring, "held-out release changed")
    rows.append(final)
    if mode == "stale":
        # The frozen model only receives the old role, including on the test board.
        proposed = [[((v, 1),) for v in model[g]] for g in ids]
        result["roles_after"] = len(set(ids))
    else:
        new_ids, children, new_rows = _classes(rows, ids)
        proposed = [new_rows[i] for i in new_ids]
        result["roles_after"] = len(new_rows)
        result["refined_bytes"] = _size([inputs, fields, spellings, new_ids, children, new_rows])
        for i, pair in enumerate(rows):
            for move in range(2):
                _check(_same(proposed[i][move], pair[move]), ("refinement", i, move))
    result["action_rows"] = sum(_same(row, p) for pair, forecast in zip(rows, proposed)
                                for row, p in zip(pair, forecast))

    # Only now may the evaluator restore sensor names and polarities.
    menus = []
    if set(fields) == set(world.fields):
        for forecast in proposed:
            menu = []
            for a, row in enumerate(forecast):
                _check(len(row) == 1, "ambiguous sensor result under a fixed move")
                packed = _put(0, fields, row[0][0])
                ct = _pick(packed, world.fields) ^ world.second_flip
                if ct == 1:
                    menu.append(a)
            menus.append(menu)
    target = [world.menu(x) for x in settings]
    result["menus"] = sum(a == b for a, b in zip(menus, target))
    result["menu_choices"] = menus
    if trace is not None:
        example = next((dict(first=i, second=j, old_role=ids[i], move=a,
                             answers=[rows[i][a], rows[j][a]]) for j in range(4)
                        for i in range(j) for a in range(2) if ids[i] == ids[j]
                        and not _same(rows[i][a], rows[j][a])), None)
        trace.update(labeled_settings=settings, spellings=spellings, action_rows=rows,
                     heldout_commitment=commitment, stale_counterexample=example,
                     new_roles=new_ids, new_children=children, true_menus=target, menus=menus)
    return result


def _run_arm(world, mode, base, probes, fresh, shuffle_seed, schedule=None, trace=None):
    """Replay every control independently, including the acquisition stage."""
    issuer = _Issuer(world, trace is not None)
    d = world.d
    record = dict(costs=issuer.costs, concealed=0)
    if mode in ("groups", "lookup", "oracle", "stale"):
        record.update(heldout=0, abstentions=2, incorrect=0)
    if mode in ("groups", "stale"):
        record.update(roles_after=0, menus=0, action_rows=0)
    if mode == "oracle":
        # Only the ceiling receives the true addresses. It never advises another arm.
        inputs, fields = tuple(sorted(world.inputs)), tuple(sorted(world.fields))
        record.update(_reveal(issuer, world, inputs, fields, base, fresh, mode))
        return record, ()

    if mode == "matched_log":
        # Re-issue the entire supported log before fitting. Only the requested
        # settings are matched. No active answers, ordering tags or branch IDs.
        discovery, extra = schedule
        log = {x: issuer.read(x) for x in discovery}
        log.update((x, issuer.read(x, phase="concealed_extra")) for x in extra)
        observe = log.__getitem__
    elif mode in ("marginals", "independent_pairing"):
        # A product law is represented without expanding 2^128 cells. Its equality
        # test is exactly equality of all marginals (all discovery bags have size 32).
        def observe(x):
            return _marginals(issuer.read(x))
    else:
        observe = issuer.read
    steps = [] if trace is not None else None
    evidence, stop = _find(d, base, Random(probes), observe, steps)
    inputs = tuple(sorted(pair[0] for pair in evidence))
    question = [] if trace is not None else None
    fields = _question(*evidence[0][3:], question) if evidence else ()

    # R3. Commit and privately score BEFORE issuing any extra bag or label.
    frozen = (inputs, fields)
    record.update(inputs=inputs, fields=fields, stop=stop, evidence_bytes=_size(evidence),
                  inputs_exact=int(set(inputs) == set(world.inputs)),
                  fields_exact=int(set(fields) == set(world.fields)))
    schedule = (tuple(issuer.settings), ())
    if trace is not None:
        trace.update(base=base, discovery_settings=schedule[0], endpoint_bags=evidence,
                     sparse_question=question, frozen=frozen, reads=issuer.replay, bisections=steps)
    if mode in ("marginals", "independent_pairing"):
        _check(not evidence, "individual marginal exposes a switch")
        # Diagnostic: capability *even given* the four settings, without feeding the
        # true fields back into discovery or step 4. The evaluator scores the two
        # designated product coordinates against their joint truth.
        issued = [issuer.read(_put(base, world.inputs, k), phase="control_diagnostic")
                  for k in range(4)]
        marg = [_marginals(row) for row in issued]
        record["roles_before"] = len(set(marg))
        record["single_rates_correct"] = sum(2*ones == total for r in marg for ones, total in r)
        record["model_bytes"] = _size(marg)
        if mode == "independent_pairing":
            rows = [_product(row, world.fields) for row in issued]
            _check(all(row == ((0, 256), (1, 256), (2, 256), (3, 256)) for row in rows),
                   "within-board independent pairing")
            record["concealed"] = sum(_same(_project(x, world.fields), p)
                                      for x, p in zip(issued, rows))
            record["product_denominator"] = 1024
        else:
            record["joint_abstentions"] = 4
        return record, schedule

    if len(inputs) != 2:
        record["downstream_skipped"] = "no input pair"
        return record, schedule

    spellings = [_pick(base, inputs) ^ i for i in range(4)]
    settings = tuple(_put(base, inputs, s) for s in spellings)
    schedule = (schedule[0], settings)
    rows = ([log[x] for x in settings] if mode == "matched_log" else
            [issuer.read(x, phase="concealed_extra") for x in settings])
    blocks = [_project(row, fields) for row in rows]
    ids, reverse, shared = _classes([(row,) for row in blocks])
    record["roles_before"] = len(shared)
    if mode in ("raw_joint", "matched_log"):
        predictions = [_project(row, fields) for row in rows]
        record["model_bytes"] = _size([inputs, fields, spellings, rows])
    elif mode == "block_only":
        predictions = blocks
        record["model_bytes"] = _size([inputs, fields, spellings, blocks])
    else:
        if mode == "shuffled":
            Random(shuffle_seed).shuffle(ids)
            reverse = [[i for i, g in enumerate(ids) if g == key] for key in range(len(shared))]
        predictions = [shared[g][0] for g in ids]
        record["model_bytes"] = _size([inputs, fields, spellings, ids, reverse, shared])
    record["concealed"] = sum(_same(x, p) for x, p in zip(blocks, predictions))
    record["changed_rows"] = 4 - record["concealed"]
    if mode != "shuffled":
        _check(record["concealed"] == 4, ("covered forecast changed", mode, predictions))
    if trace is not None:
        trace.update(concealed=blocks, roles=ids, reverse=reverse,
                     separating_rows=[_project(row, fields) for row in evidence[0][3:]])
    if mode in ("groups", "lookup", "stale"):
        record.update(_reveal(issuer, world, inputs, fields, base, fresh, mode, ids, trace))
    _check(frozen == (inputs, fields), "addresses changed")
    return record, schedule


def trial(d, seed, referee, trace=False):
    """One private key. The caller controls development vs scored seed allocation."""
    from time import process_time_ns
    stream = Random(seed)
    world = _World(d, Random(stream.getrandbits(256)), referee)
    base = stream.getrandbits(d)
    probes = stream.getrandbits(256)
    redraw = Random(stream.getrandbits(256))
    fresh = tuple(redraw.getrandbits(d) for _ in range(4))
    shuffle_seed = stream.getrandbits(256)
    arms = {}
    log = {"referee": referee} if trace else None
    schedule = None
    for mode in ("groups", "marginals", "independent_pairing", "raw_joint", "matched_log",
                 "block_only", "shuffled", "lookup", "stale", "oracle"):
        t = process_time_ns()
        rec, observed = _run_arm(world, mode, base, probes, fresh, shuffle_seed, schedule,
                                 log if mode == "groups" else None)
        rec["cpu_ns"] = process_time_ns() - t
        arms[mode] = rec
        if mode == "groups":
            schedule = observed
        elif mode in ("raw_joint", "matched_log", "block_only", "shuffled", "lookup", "stale"):
            _check(observed == schedule, ("unmatched acquisition schedule", mode))
    a = arms["groups"]
    for mode in ("raw_joint", "matched_log", "block_only"):
        _check(all(a[k] == arms[mode][k] for k in ("inputs", "fields", "concealed")),
               ("matched support", mode))
    _check(arms["oracle"]["heldout"] == 2, "ceiling failed")
    _check(arms["lookup"]["abstentions"] == 2, "unseen lookup leaked")

    required = dict(inputs_exact=1, fields_exact=1, roles_before=2, concealed=4,
                    heldout=2, roles_after=4, action_rows=8, menus=4)
    failed = [k for k, expected in required.items() if a.get(k) != expected]
    pairs = {}
    for mode in ("marginals", "independent_pairing", "raw_joint", "matched_log",
                 "block_only", "shuffled"):
        pairs[mode] = [a["concealed"], arms[mode]["concealed"]]
    for mode in ("marginals", "independent_pairing"):
        pairs["input_recovery_" + mode] = [a["inputs_exact"], arms[mode]["inputs_exact"]]
    for mode in ("lookup", "stale", "oracle"):
        pairs["heldout_" + mode] = [a["heldout"], arms[mode]["heldout"]]
    for field in ("action_rows", "menus"):
        pairs[field + "_stale"] = [a[field], arms["stale"][field]]
    result = dict(arms=arms, passed=not failed, failures=failed, comparisons=pairs,
                  truth=dict(inputs=world.inputs, fields=world.fields,
                             flips=[world.first_flip, world.second_flip]))
    if "model_bytes" in a:
        result["index_net_bytes"] = a["model_bytes"] - arms["block_only"]["model_bytes"]
        result["decisions_changed"] = dict(
            concealed_vs_blocks=a["changed_rows"],
            withheld_vs_stale=sum(x != y for x, y in zip(a["predictions"], arms["stale"]["predictions"])),
            menus_vs_stale=sum(x != y for x, y in zip(a["menu_choices"], arms["stale"]["menu_choices"])))
    if trace:
        result["trace"] = log
    return result


def checks(referee):
    """Structural checks on a public development fixture only."""
    _check(_same(((1, 2), (3, 2)), ((1, 1), (3, 1))), "proportions")
    _check(not _same(((1, 2), (3, 1)), ((1, 1), (3, 1))), "unequal proportions")
    # Bit 0 varies first and cancels only after marginal pruning.
    a, b = _bag((0, 1, 6, 7)), _bag((2, 3, 4, 5))
    _check(_question(a, b) == (1, 2), "decoy pruning")
    _check(_classes([(a,), (a,), (b,)])[0] == [0, 0, 1], "interning")
    _check(_unary([(0, _bag([0])), (1, _bag([1])), (2, _bag([1]))], 3, 1) is None,
           "inconsistent unary prediction")
    _check(_unary([(0, _bag([1])), (1, _bag([0])), (2, _bag([1]))], 3, 1) == 0,
           "unary prediction")
    _check(_schedule(0, (0, 3), (16, 32, 64, 128))[1] == [16, 33, 72, 137], "R3")
    world = _World(8, Random(15704), referee)
    issuer = _Issuer(world)
    for i in range(4):
        row = issuer.read(_put(0, world.inputs, i))
        _check(sum(n for _, n in row) == 32 and set(_marginals(row)) == {(16, 32)}, "balance")
        _check(len(_project(row, world.fields)) == 2, "two distinct branch answers")
    issuer.read(0)
    _check(issuer.costs["discovery"]["repeated"] == 1, "bag cache")
