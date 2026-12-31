"""183 scope, fixed schedule and label-only caption bookkeeping. CPU only."""
import math


if __package__:
    from . import budget175, guard, refresh
else:
    import budget175
    import guard
    import refresh


check = guard.check
FORMAT = 'CSNEURAL183-1'
ROUNDS = 9
BATCH = 32
READOUT_BYTES = 144 * guard.MIB
CAPACITY = budget175.MAX_DIRECTIONS183


def learning_rate(epoch):
    """Same step size for both arms, including newly attached directions."""
    check(type(epoch) is int and 0 <= epoch < ROUNDS)
    return 3.e-4 * (.55 + .45 * math.cos(math.pi * epoch / (ROUNDS - 1)))


class Bank(refresh.PassBank):
    """Keep the target eligibility byte out of every AV evidence channel.

    The packed census needs this byte to select caption targets. Restore it
    only for storage, after collecting predictions made with no visible text.
    Both discovery and subsequent role fitting access the censored rows().
    """
    def observe(self, pending, first):
        records = {}
        for delay, (inputs, outcomes, sources, present) in pending.items():
            full, av = inputs
            check(full.shape == (len(present), 73) and not full[:, 64:].any())
            metadata = full.copy()
            metadata[:, 72] = present
            records[delay] = ((metadata, av), outcomes, sources, present)
        super().observe(records, first)

    def rows(self, scope_index):
        x, y, sources = super().rows(scope_index)
        if not scope_index % 2:
            x[:, 64:] = 0
        return x, y, sources


def decide(summary, updates):
    """There is one analysis endpoint. Partial runs only report diagnostics."""
    check(summary['records'] > 0)
    complete = updates == 512 + ROUNDS*3600 and summary['records'] == 400
    decision = {k: summary.pop(k) for k in ('forecast_pass', 'math_advantage')}
    summary['decision'] = decision if complete else None
    return summary
