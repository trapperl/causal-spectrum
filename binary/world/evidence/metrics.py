"""166 post-lock scoring. Inputs are in tape order. No article keys leave this module.

Rates, score differences and Brier errors are displayed in millionths. Each
interval also gives [numerator, denominator] in those units for exact tests.
Counts and totals of G, H and X are separate from the displayed rates.
"""

from collections import Counter
from fractions import Fraction
from itertools import product
import random

M = 1_000_000
DRAWS = 2_000
SEED = 166
ARMS = ("decision", "impurity", "single", "no_views", "cutoff", "forest")
MODES = ("strict", "budgeted")
SPLITS = ("all", "answerable", "unsupported")
STATUS = ("OK", "NO_SUPPORT", "UNRESOLVED")
DENOMINATOR = dict(overall_f1="all", unsupported_em="u", unsupported_refusal="u",
                   answerable_f1="a", retained_exact="k", gross_loss="a")


def _mean(n, d):
    """Nearest integer for display only. Missing rates stay undefined."""
    if not d:
        return None
    return (n + d // 2) // d if n >= 0 else -_mean(-n, d)


def _difference(a, b):
    return [x - y for x, y in zip(a, b)]


class _Bootstrap:
    """Reuse the same article draws and each draw's denominators across contrasts."""

    def __init__(self, rows):
        titles = sorted({r["article"] for r in rows})
        self.n = len(titles)
        indices = {name: i for i, name in enumerate(titles)}
        self.groups = [indices[r["article"]] for r in rows]
        self.counts = {key: [0] * self.n for key in ("all", "a", "u", "k", "emit")}
        for i, r in zip(self.groups, rows):
            self.counts["all"][i] += 1
            self.counts["a"][i] += 1 - r["u"]
            self.counts["u"][i] += r["u"]
            self.counts["k"][i] += r["emitted"] * (1 - r["u"]) * r["em"]
            self.counts["emit"][i] += r["emitted"]
        rng = random.Random(SEED)
        self.samples = [[rng.randrange(self.n) for _ in titles] for _ in range(DRAWS)]
        self.draws = {key: self._sums(v) for key, v in self.counts.items()}

    def _sums(self, values):
        return [sum(map(values.__getitem__, sample)) for sample in self.samples]

    def interval(self, values, key, factor=1):
        # Numerators already in millionths. Defer all rounding until after deciding.
        nums = self._sums(values)
        den = self.draws[key]
        valid = sum(d > 0 for d in den)
        if valid < 1900:
            raise ValueError("insufficient defined article draws")
        draws = sorted(Fraction(n, factor * d) for n, d in zip(nums, den) if d)
        trim = valid // 40
        point = Fraction(sum(values), factor * sum(self.counts[key]))
        stats = dict(point=point, lo=draws[trim], hi=draws[-trim - 1])
        return dict(valid=valid, undefined=DRAWS - valid,
                    exact={k: [v.numerator, v.denominator] for k, v in stats.items()},
                    **{k: _mean(v.numerator, v.denominator) for k, v in stats.items()})


def _validate(rows, predictions):
    if not rows or set(predictions) != {*ARMS, "constant"}:
        raise ValueError("missing questions or wrong set of arms")
    for r in rows:
        u, e, f = r["u"], r["em"], r["f"]
        if (any(r[k] not in (0, 1) for k in ("u", "em", "em0", "emitted", "collision"))
                or not 0 <= f <= M or (e and f != M) or r["f0"] != M * r["em0"]
                or (u and (r["f0"] != M or f != e * M))):
            raise ValueError("inconsistent normalized credit")
        if r["emitted"]:
            if (r["g"], r["h"], r["xloss"]) != (u * (M - f), (1 - u) * f, M * (1 - u) * e):
                raise ValueError("inconsistent protection accounts")
        elif (e, f) != (r["em0"], r["f0"]):
            raise ValueError("old refusal not scored as blank")
    for arm, preds in predictions.items():
        if len(preds) != len(rows):
            raise ValueError("incomplete prediction tape")
        actions, cells = {}, {}
        for r, p in zip(rows, preds):
            if (p is not None) != bool(r["emitted"]):
                raise ValueError("prediction tape changed the old emission mask")
            if p is None:
                continue
            if arm != "cutoff" and not (0 <= p["pu"] <= M and 0 <= p["px"] <= M):
                raise ValueError("invalid event probabilities")
            if arm == "constant":
                continue
            score, status = p["score"], p["status"]
            choices = tuple(p[k] for k in MODES)
            if (status not in STATUS or score < 0 or (status != "OK" and score)
                    or (not score and any(choices)) or any(x not in (0, 1) for x in choices)
                    or actions.setdefault(score, choices) != choices):
                raise ValueError("forbidden veto, unsupported score or split tie")
            if arm == "decision":
                frozen = (score, status, p["pu"], p["px"])
                if cells.setdefault(p["cell"], frozen) != frozen:
                    raise ValueError("inconsistent primary leaf predictions")
        for column in zip(*(actions[score] for score in sorted(actions))):
            if sorted(column) != list(column):
                raise ValueError("veto is not a score threshold")


def _policy(rows, preds, mode, boot):
    """Use actual old branch decisions for transitions and rendered credit for EM/F1."""
    counts = {key: Counter() for key in SPLITS}
    vectors = {name: [0] * boot.n for name in DENOMINATOR}
    for i, r, p in zip(boot.groups, rows, preds):
        veto = p is not None and p[mode]
        u, old = r["u"], r["emitted"]
        em, f = (r["em0"], r["f0"]) if veto else (r["em"], r["f"])
        if old and not veto and not u and em:
            vectors["retained_exact"][i] += M
        if veto:
            vectors["overall_f1"][i] += f - r["f"]
            if u:
                vectors["unsupported_em"][i] += M * (em - r["em"])
                vectors["unsupported_refusal"][i] += M
            else:
                vectors["answerable_f1"][i] += f - r["f"]
                vectors["gross_loss"][i] += r["h"]
        for part in ("all", "unsupported" if u else "answerable"):
            c = counts[part]
            c["n"] += 1
            c["em"] += em
            c["f"] += f
            c["old_refusal"] += 1 - old
            if p is not None:
                c[p["status"]] += 1
            if veto:
                c["veto"] += 1
                c["g"] += r["g"]
                c["h"] += r["h"]
                if u:
                    c["unsupported"] += 1
                elif r["em"]:
                    c["exact"] += 1
                elif r["f"]:
                    c["partial"] += 1
                else:
                    c["zero"] += 1
    result = {}
    for part, c in counts.items():
        n, v = c["n"], c["veto"]
        blank = c["old_refusal"] + v
        result[part] = dict(
            questions=n, em_count=c["em"], f1_sum=c["f"], refusals=blank,
            em=_mean(M * c["em"], n), f1=_mean(c["f"], n),
            refusal=_mean(M * blank, n), coverage=_mean(M * (n - blank), n),
            new_refusals=v, precision=_mean(M * c["unsupported"], v),
            withheld={k: c[k] for k in ("unsupported", "exact", "partial", "zero")},
            lost_correct=c["exact"], gross_credit_lost=c["h"],
            partial_credit_lost=c["h"] - M * c["exact"], unsupported_gain=c["g"],
            unchanged=n - v, no_support=c["NO_SUPPORT"], unresolved=c["UNRESOLVED"],
            transitions=dict(refuse_refuse=c["old_refusal"], refuse_emit=0,
                             emit_refuse=v, emit_emit=n - blank))
    if mode is None:
        return result, vectors
    result["intervals"] = {key: boot.interval(vec, DENOMINATOR[key])
                           for key, vec in vectors.items()}
    a, u, k = (sum(boot.counts[key]) for key in ("a", "u", "k"))
    h, lost = sum(vectors["gross_loss"]), counts["all"]["exact"]
    if mode == "strict":
        result["safe"] = lost == h == 0
    else:
        result["safe"] = (50 * lost <= k and 100 * h <= M * a
                          and 100 * sum(vectors["answerable_f1"]) >= -M * a)
    result["targets"] = (20 * sum(vectors["unsupported_refusal"]) >= M * u
                         and 20 * sum(vectors["unsupported_em"]) >= M * u
                         and 100 * sum(vectors["overall_f1"]) >= M * len(rows))
    return result, vectors


def _forecasts(rows, predictions, boot):
    result, errors = {}, {}
    total = sum(boot.counts["emit"])
    for arm, preds in predictions.items():
        if arm == "cutoff":
            continue
        bins = {key: [[0, 0, 0] for _ in range(10)] for key in ("pu", "px")}
        errs = {key: [0] * boot.n for key in bins}
        states = Counter()
        for i, r, p in zip(boot.groups, rows, preds):
            if p is None:
                continue
            states[p.get("status", "OK")] += 1
            states["both_low"] += max(p["pu"], p["px"]) < M // 4
            for key, y in (("pu", r["u"]), ("px", (1 - r["u"]) * r["em"])):
                prob = p[key]
                errs[key][i] += (prob - M * y) ** 2
                bucket = bins[key][min(9, 10 * prob // M)]
                bucket[0] += 1
                bucket[1] += prob
                bucket[2] += y
        errors[arm] = dict(errs, mean=[u + x for u, x in zip(errs["pu"], errs["px"])])
        result[arm] = dict(
            n=total, states={key: states[key] for key in (*STATUS, "both_low")},
            fractions={key: _mean(M * states[key], total) for key in (*STATUS, "both_low")},
            squared_error_sums={key: sum(v) for key, v in errs.items()},
            brier={key: _mean(sum(v), M * total * (2 if key == "mean" else 1))
                   for key, v in errors[arm].items()},
            tenths={key: [dict(n=n, forecast=_mean(s, n), observed=_mean(M * y, n))
                          for n, s, y in groups] for key, groups in bins.items()})
    result["reduction_vs"] = {
        arm: {key: boot.interval(_difference(v, errors["decision"][key]), "emit",
                                 M * (2 if key == "mean" else 1))
              for key, v in errors[arm].items()}
        for arm in ("constant", "forest")}
    return result


def bounds(cells, answerable, exact, unsupported):
    """Upper bound on G, in millionths of an answer. Prices in quarters."""
    cells = list(cells)
    prices = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256)
    strict = sum(g for g, h, x in cells if h == x == 0)
    # 400 times (a B_H + b B_X + sum positive residuals), no budget rounding.
    def charge(a4, b4):
        residual = sum(max(0, 4 * g - a4 * h - b4 * x) for g, h, x in cells)
        return M * (a4 * answerable + 2 * b4 * exact) + 100 * residual

    upper, a, b = min((charge(a, b), a, b) for a, b in product(prices, repeat=2))
    return dict(cells=len(cells), strict_optimum=strict, budgeted_upper=[upper, 400],
                prices_in_quarters=[a, b], strict_below_target=20 * strict < M * unsupported,
                budgeted_below_target=20 * upper < 400 * M * unsupported)


def _collisions(rows, preds, paths, support):
    cells = {}
    for r, p in zip(rows, preds):
        if p is None:
            continue
        key = p["cell"]
        c = cells.setdefault(key, dict(cell=key, status=p["status"], score=p["score"],
                                      strict=p["strict"], budgeted=p["budgeted"],
                                      n=0, g=0, h=0, x=0))
        c["n"] += 1
        c["g"] += r["g"]
        c["h"] += r["h"]
        c["x"] += r["xloss"]
    eligible = [c for c in cells.values() if c["status"] == "OK"]
    conflicts = [c for c in cells.values() if c["g"] and (c["h"] or c["x"])]
    conflicts.sort(key=lambda c: (-c["n"], c["cell"]))

    def limits(group):
        return bounds(((c["g"], c["h"], c["x"]) for c in group),
                      support["answerable"], support["K"], support["unsupported"])

    # The whole-cell oracle may use any supported leaf. Separately show the
    # tighter diagnostic for the actual rankings, which cannot veto at zero.
    positive = [c for c in eligible if c["score"] > 0]
    return dict(supported=limits(eligible), positive_score=limits(positive),
                available_g_by_status={s: sum(c["g"] for c in cells.values()
                                               if c["status"] == s) for s in STATUS},
                zero_score_g=sum(c["g"] for c in eligible if not c["score"]),
                positive_score_g_kept={mode: sum(c["g"] for c in positive if not c[mode])
                                       for mode in MODES},
                conflicts=len(conflicts),
                largest=[dict(c, path=paths.get(c["cell"])) for c in conflicts[:10]])


def evaluate(rows, predictions, paths):
    """Score one locked tape of old results and all locked policies."""
    _validate(rows, predictions)
    boot = _Bootstrap(rows)
    support = dict(questions=len(rows), articles=boot.n, answerable=sum(boot.counts["a"]),
                   unsupported=sum(boot.counts["u"]), emitted=sum(boot.counts["emit"]),
                   K=sum(boot.counts["k"]), sentinel_collisions=sum(r["collision"] for r in rows))
    report = dict(support=support, scale=M, bootstrap=dict(draws=DRAWS, seed=SEED,
                  unit="article", trim_divisor=40), arms={}, decision_minus={})
    report["165"], _ = _policy(rows, [None] * len(rows), None, boot)
    for mode in MODES:
        gains = {}
        for arm in ARMS:
            policy, vec = _policy(rows, predictions[arm], mode, boot)
            report["arms"].setdefault(arm, {})[mode] = policy
            gains[arm] = vec["overall_f1"]
        report["decision_minus"][mode] = {
            arm: boot.interval(_difference(gains["decision"], gains[arm]), "all")
            for arm in ARMS if arm != "decision"}
    report["forecasts"] = _forecasts(rows, predictions, boot)
    report["collisions"] = _collisions(rows, predictions["decision"], paths, support)
    return report


def _at(interval, statistic="point"):
    return Fraction(*interval["exact"][statistic])


def _decision(left, right):
    # A failure on either tape suffices. Only fresh intervals enter this decision.
    ci = left["intervals"]
    if (not all(p["safe"] and _at(p["intervals"]["overall_f1"]) > 0 for p in (left, right))
            or _at(ci["unsupported_em"], "hi") < M // 20):
        return "no"
    if (left["targets"] and right["targets"] and _at(ci["overall_f1"], "lo") > 0
            and _at(ci["unsupported_em"], "lo") > 0):
        return "yes"
    return "inconclusive"


def verdict(fresh, dev):
    """Apply desk/166 §7 without using formatted scores or selecting an arm."""
    outcomes = {arm: {mode: _decision(fresh["arms"][arm][mode], dev["arms"][arm][mode])
                      for mode in MODES} for arm in ARMS}
    safe = {arm: all(t["arms"][arm]["budgeted"]["safe"] for t in (fresh, dev))
            for arm in ARMS}
    result = outcomes.pop("decision")
    result.update(rivals=outcomes, budgeted_safe=safe)
    diff = fresh["decision_minus"]["budgeted"]["impurity"]
    replay = dev["decision_minus"]["budgeted"]["impurity"]
    if not safe["impurity"]:
        result["advantage"] = "inconclusive"
    elif (result["budgeted"] == "yes" and _at(diff) >= M // 200
          and _at(diff, "lo") > 0 and _at(replay) > 0):
        result["advantage"] = "yes"
    elif _at(diff, "hi") < M // 200:
        result["advantage"] = "no"
    else:
        result["advantage"] = "inconclusive"
    result["safe_fresh_matches_or_better"] = [
        arm for arm, diff in fresh["decision_minus"]["budgeted"].items()
        if safe[arm] and _at(diff) <= 0]
    result["component_worse_than_constant"] = {
        name: [key for key in ("pu", "px")
               if _at(tape["forecasts"]["reduction_vs"]["constant"][key]) < 0]
        for name, tape in (("fresh", fresh), ("development", dev))}
    mean = fresh["forecasts"]["reduction_vs"]["constant"]["mean"]
    useful = not result["component_worse_than_constant"]["fresh"] and _at(mean, "lo") > 0
    result["forecast"] = "yes" if useful else "not established"
    return result
