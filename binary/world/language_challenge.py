"""Write a held-out, paired QA challenge. Usage: language_challenge.py OUTPUT.tsv"""
import argparse
import random
from itertools import product
from pathlib import Path


VERBS = ("mip", "zorp", "glun", "prib", "wug", "plim", "vemp", "ralm", "kesp", "tiv")
COLORS = "red blue green purple pink orange white black yellow brown".split()


def lookup(i, names, rng):
    x, y, z, w, a, b, c, d = names
    k = i % 5
    if k == 4:
        return (f"Who carries the {a}?", (x, y), "{} carries the " + a,
                [f"{z} carries the {b}", f"{x} owns a {c}", f"{y} owns a {d}"])
    if k == 3:
        return (f"Where does {x} live?", (a, b), f"{x} lives in {{}}",
                [f"{y} lives in {c}", f"{z} lives in {a}", f"{w} lives in {b}"])
    base, verb = (("own", "owns"), ("carry", "carries"), ("have", "has"))[k]
    other = "carries" if base == "own" else "owns"
    return (f"What does {x} {base}?", (a, b), f"{x} {verb} a {{}}",
            [f"{y} {verb} a {c}", f"{z} {other} the {a}", f"{w} {other} the {b}"])


def compose(i, names, rng):
    x, y, _, _, a, b, c, _ = names
    verb = ("owns", "has")[i % 2]
    q = f"What color is the item {x} {verb}?"
    u, v, s, t = rng.sample(COLORS, 4)
    facts = [f"{y} {verb} a {c}", f"The {c} is {s}"]
    # Intervene on the first link in half the pairs and the second in the rest.
    if i % 4 < 2:
        facts += [f"The {a} is {u}", f"The {b} is {v}"]
        return q, (u, v), f"{x} {verb} a {{}}", facts, (a, b)
    facts += [f"{x} {verb} a {a}", f"The {b} is {t}"]
    return q, (u, v), f"The {a} is {{}}", facts


def nonce(i, names, rng):
    x, y, z, w, a, b, c, d = names
    j = (i // 2) % len(VERBS)
    base, other = VERBS[j], VERBS[(j + 1) % len(VERBS)]
    if i % 2:
        return (f"Who {base}s {a}?", (x, y), f"{{}} {base}s {a}",
                [f"{z} {base}s {b}", f"{x} {other}s {c}", f"{y} {other}s {d}"])
    return (f"What does {x} {base}?", (a, b), f"{x} {base}s a {{}}",
            [f"{y} {base}s a {c}", f"{z} {other}s a {a}", f"{w} {other}s a {b}"])


def challenge():
    rng = random.Random(92173)
    # One common alphabet for people, objects and places. No repeated names
    # across pairs, no type markers, and every noun can take the article "a".
    pool = ["".join(p).capitalize() for p in
            product("bdgklmnprt", "aeiou", "fjvzx", "aeiou", "bgkmpvz")]
    rng.shuffle(pool)
    for make in (lookup, compose, nonce):
        for i in range(100):
            names = [pool.pop() for _ in range(8)]
            q, answers, changed, facts, *link = make(i, names, rng)
            facts.append(changed)
            rng.shuffle(facts)
            template = ". ".join(facts) + "."
            pair = [template.format(token) for token in (link[0] if link else answers)]
            assert sum(a != b for a, b in zip(*map(str.split, pair))) == 1
            assert answers[0] != answers[1]
            for label, k in zip("ab", rng.sample((0, 1), 2)):
                assert answers[k] in pair[k].replace(".", "").split()
                yield f"{make.__name__}{i+1:03d}{label}", pair[k], q, answers[k]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("w", encoding="utf-8", newline="") as out:
        for record in challenge():
            print(*record, sep="\t", file=out)
