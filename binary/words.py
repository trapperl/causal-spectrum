"""Learn which words go with what a player is doing and thinking.

Each lesson is a set of facts from the player's own state and one sentence.
Nothing marks which word belongs to which fact. The learner counts what word
came next after the last two words, then asks which single fact best explains
the differences. It repeats that question until the facts settle the word.
Counts and comparisons are integers. There are no gradients.
"""

from collections import Counter, defaultdict

END = "</s>"


def tokens(text):
    out = []
    for w in text.split():
        tail = []
        while w and w[-1] in ".,!?":
            tail.append(w[-1])
            w = w[:-1]
        out += ([w] if w else []) + tail[::-1]
    return out


def join(words):
    text = " ".join(words)
    for p in ".,!?":
        text = text.replace(" "+p, p)
    return text


class Words:
    """Names for facts, plus a tree of questions for every recent pair of words.

    First it finds names. If a word nearly always comes with one value of a
    fact, and each value has its own word, those words are the same KIND of
    word. "e4" and "c6" become <square>, so what it learns around one square
    holds for all of them. Then it learns which kind or word comes next.
    """

    def __init__(self, depth=6, support=3):
        self.depth, self.support = depth, support
        self.lessons = Counter()          # (facts, words) -> times heard
        self.names, self.trees, self.cover, self.tracked = {}, {}, {}, set()

    def hear(self, facts, sentence):
        self.lessons[tuple(sorted(facts.items())), tuple(tokens(sentence))] += 1

    def _find_names(self):
        value, word, both = Counter(), defaultdict(Counter), defaultdict(Counter)
        for (facts, words), n in self.lessons.items():
            present = set(words)
            for k, v in facts:
                value[k, v] += n
                for w in present:
                    both[k, v][w] += n
                    word[k][w] += n
        total = Counter()
        for (k, _), n in value.items():
            total[k] += n
        self.names = {}
        for key in total:
            table = {}
            for (k, v), n in value.items():
                if k != key or not v or n < self.support:
                    continue
                # Share of lessons with this value that say w, minus the
                # share without it, in thousandths. The best one names it.
                rest = max(1, total[key]-n)
                lift = {w: 1000*c//n - 1000*(word[key][w]-c)//rest for w, c in both[k, v].items()}
                w = max(lift, key=lambda w: (lift[w], w))
                if lift[w] >= 300:
                    table[v] = w
            # Two values with one name are not told apart by it.
            uses = Counter(table.values())
            table = {v: w for v, w in table.items() if uses[w] == 1}
            if len(table) >= 3:
                self.names[key] = table

    def _find_cover(self):
        """Which words show that an optional fact has been voiced?

        "turning" is only ever heard when there is a turn, so saying it
        covers the turn. Facts that are always present need no tracking.
        """
        total, there = 0, Counter()
        word, both = Counter(), Counter()
        for (facts, words), n in self.lessons.items():
            total += n
            present = [k for k, v in facts if v]
            for k in present:
                there[k] += n
            for w in set(words):
                word[w] += n
                for k in present:
                    both[k, w] += n
        self.cover = defaultdict(set)
        for (k, w), n in both.items():
            if 10*there[k] <= 8*total and 100*n >= 99*word[w] and 20*n >= there[k]:
                self.cover[w].add(k)
        self.tracked = set().union(*self.cover.values()) if self.cover else set()

    def _left(self, facts, said):
        """How many present facts still have no word. Three means many."""
        return str(min(3, sum(1 for k in self.tracked if facts.get(k) and k not in said)))

    def _kinds(self, facts, w):
        return [k for k, table in self.names.items() if table.get(facts.get(k)) == w]

    def learn(self):
        self._find_names()
        self._find_cover()
        # When a word could name two facts, go by where it is unmistakable.
        clear = defaultdict(Counter)
        for (facts, words), n in self.lessons.items():
            f, last = dict(facts), ""
            for w in words:
                kinds = self._kinds(f, w)
                if len(kinds) == 1:
                    clear[last][kinds[0]] += n
                last = w
        rows = defaultdict(Counter)
        for (facts, words), n in self.lessons.items():
            f, last, out = dict(facts), "", []
            for w in words:
                kinds = self._kinds(f, w)
                out.append("<"+max(kinds, key=lambda k: (clear[last][k], k))+">" if kinds else w)
                last = w
            past, said = ["", "", "", ""], set()
            for w, heard in zip(out + [END], words + ("",)):
                asked = facts + (("word 3 back", past[-3]), ("word 4 back", past[-4]),
                                 ("left to say", self._left(f, said)))
                rows[past[-2], past[-1]][asked, w] += n
                past.append(w)
                said |= self.cover.get(heard, set())
        self.trees = {k: self._grow([(dict(f), w, n) for (f, w), n in c.items()], self.depth)
                      for k, c in rows.items()}

    def _grow(self, rows, depth):
        nxt = Counter()
        for _, w, n in rows:
            nxt[w] += n
        node = dict(next=dict(sorted(nxt.items(), key=lambda t: (-t[1], t[0]))))
        if depth == 0 or len(nxt) == 1:
            return node
        # Ask about the fact that best separates the words. Pairs of lessons
        # with different next words are what a good question pulls apart.
        def mixed(c):
            n = sum(c.values())
            return n*n - sum(x*x for x in c.values())
        total, count, best = mixed(nxt), sum(nxt.values()), None
        for key in sorted({k for f, _, _ in rows for k in f}):
            by = defaultdict(Counter)
            for f, w, n in rows:
                by[f.get(key, "")][w] += n
            if len(by) < 2:
                continue
            # Mixed pairs left, scaled by group size. Many-valued facts pay
            # for every group they create.
            left = sum(mixed(c)*count // sum(c.values()) for c in by.values())
            left += len(by)*count
            if best is None or left < best[0]:
                best = left, key, by
        if best is None or 20*best[0] >= 19*total:
            return node
        node["ask"] = key = best[1]
        parts = defaultdict(list)
        for f, w, n in rows:
            parts[f.get(key, "")].append((f, w, n))
        node["if"] = {v: self._grow(p, depth-1) for v, p in parts.items()}
        return node

    def options(self, past, facts, said=()):
        """Follow the learned questions. Stop at a value it has never met."""
        node, used = self.trees.get((past[-2], past[-1])), []
        facts = dict(facts, **{"word 3 back": past[-3], "word 4 back": past[-4],
                                "left to say": self._left(facts, said)})
        while node and "ask" in node:
            child = node["if"].get(facts.get(node["ask"], ""))
            if child is None:
                break
            used.append(node["ask"])
            node = child
        return (node["next"] if node else {END: 1}), used

    def say(self, facts, rng=None, limit=40):
        """Speak one word at a time. An rng picks among familiar phrasings."""
        past, out, said = ["", "", "", ""], [], set()
        while len(out) < limit:
            nxt, _ = self.options(past, facts, said)
            # A kind of word is only usable if this moment has a name for it.
            usable = {w: c for w, c in nxt.items() if not w.startswith("<") or w == END or
                      facts.get(w[1:-1]) in self.names.get(w[1:-1], {})} or {END: 1}
            if rng is None:
                w = next(iter(usable))
            else:
                n = rng.randrange(sum(usable.values()))
                for w, c in usable.items():
                    n -= c
                    if n < 0:
                        break
            if w == END:
                break
            past.append(w)
            out.append(self.names[w[1:-1]][facts[w[1:-1]]] if w.startswith("<") else w)
            said |= self.cover.get(out[-1], set())
        return join(out)

    def meanings(self, least=8):
        """For each word, the single fact value heard with it most reliably."""
        word, fact, both, total = Counter(), Counter(), Counter(), 0
        for (facts, words), n in self.lessons.items():
            total += n
            for f in facts:
                fact[f] += n
            for w in set(words):
                word[w] += n
                for f in facts:
                    both[w, f] += n
        best = {}
        for (w, f), c in both.items():
            if word[w] < least or not f[1]:
                continue
            said = 1000*c//word[w]              # of times said, fact was true
            true = 1000*c//fact[f]              # of times true, word was said
            key = said*true, c, f
            if w not in best or key > best[w][0]:
                best[w] = key, f, said, true
        return {w: dict(fact=f"{f[0]}={f[1]}", said=a, true=b, heard=word[w])
                for w, (_, f, a, b) in best.items()}

    def to_dict(self):
        return dict(format="words-2", depth=self.depth, support=self.support,
                    lessons=[[list(f), list(w), n] for (f, w), n in sorted(self.lessons.items())])

    @classmethod
    def from_dict(cls, data):
        if data["format"] != "words-2":
            raise ValueError("Unknown word memory")
        me = cls(data["depth"], data["support"])
        for f, w, n in data["lessons"]:
            me.lessons[tuple(tuple(x) for x in f), tuple(w)] += n
        me.learn()
        return me
