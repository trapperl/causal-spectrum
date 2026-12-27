"""Recognition in the locked 152 session. Earlier dots are machine-only."""

from binary.stats151 import ANIMALS, aggregate


PER_ANIMAL = {"draft": 7, "surrounding": 7}
TOTAL = len(ANIMALS)*sum(PER_ANIMAL.values())


def summarize(cards, answers):
    """For t correct per animal, count C(7,k) C(7,t-k) allocations.

    Equal arm sizes reduce the two-sided comparison to abs(2*K - T).
    All cards stay in the denominator, including abstentions and near matches.
    """
    return aggregate(cards, answers, PER_ANIMAL, "surrounding", "draft")
