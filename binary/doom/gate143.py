"""Allow one preselected route change only on independent paired evidence.

Each seed contributes one shared pre-fork observation and two clean-exit
labels. Never use the seed, later frames or either outcome as query features.
"""

from math import comb


def _sample(features):
    # experience.context provides pooled brightness and scaled trits.
    v = tuple(features)
    if (len(v) != 143 or any(type(x) is not int or not 0 <= x <= 255 for x in v)
            or any(x not in (0, 12, 24) for x in v[128:])):
        raise ValueError("Expected 128 brightness means and 15 scaled trits")
    return v


def _distance(query, sample):
    # Do not let many similar pixels hide very different movement or sound.
    diff = [abs(x-y) for x, y in zip(query, sample, strict=True)]
    sight, motion, sound = sum(diff[:128]), sum(diff[128:138]), sum(diff[138:])
    # Two trit changes are tolerable in sound. A silent scene and a loud
    # localized sound differ in both level (two) and direction (one).
    if sight > 10*128 or motion > 8*10 or sound > 24:
        return None
    # Sum of three mean absolute differences times 640. Max accepted 14,592.
    return 5*sight + 64*motion + 128*sound


class Gate:
    """A local, conservative choice between two fixed continuations."""

    def __init__(self):
        self._pairs = {}

    def __len__(self):
        return len(self._pairs)

    def add(self, seed, features, baseline_win, variant_win):
        if type(seed) is not int or seed in self._pairs:
            raise ValueError("Need a distinct paired seed")
        if type(baseline_win) is not bool or type(variant_win) is not bool:
            raise ValueError("Expected two clean-exit flags")
        self._pairs[seed] = (_sample(features), baseline_win, variant_win)

    def decide(self, features):
        query = _sample(features)
        nearby = []
        for sample, baseline, variant in self._pairs.values():
            distance = _distance(query, sample)
            if distance is not None:
                nearby.append((distance, int(variant)-int(baseline)))
        # Keep all distance ties. Never let collection order break a tie.
        if len(nearby) > 12:
            limit = sorted(d for d, _ in nearby)[11]
            nearby = [(d, s) for d, s in nearby if d <= limit]
        gains = sum(s > 0 for _, s in nearby)
        losses = sum(s < 0 for _, s in nearby)
        n = gains + losses
        # Exact one-sided sign tail for the discordant pairs, at most 1/16.
        # This is an admission rule, not a guarantee on new starts. Python
        # integers keep the tail exact. Both-win and neither-win pairs abstain.
        tail = sum(comb(n, k) for k in range(losses+1))
        nearest = min((d for d, s in nearby if s), default=None)
        local = sum(s for d, s in nearby if d == nearest)
        if not nearby:
            reason = "unfamiliar"
        elif 16*tail > (1 << n):
            reason = "insufficient_advantage"
        elif local <= 0:
            reason = "nearest_conflict"
        else:
            reason = "supported"
        return dict(allow=reason == "supported", reason=reason, support=len(nearby),
                    gains=gains, losses=losses, ties=len(nearby)-n)

    def to_dict(self):
        return dict(pairs=[[seed, list(features), baseline, variant]
                           for seed, (features, baseline, variant) in sorted(self._pairs.items())])

    @classmethod
    def from_dict(cls, data):
        gate = cls()
        for pair in data["pairs"]:
            gate.add(*pair)
        return gate
