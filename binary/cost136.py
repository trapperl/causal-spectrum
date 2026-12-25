"""136. Time single-world completion on observed practice signs only."""
import argparse
from hashlib import sha256
from pathlib import Path
import platform
import resource
from time import perf_counter_ns

import numpy as np

import decide136 as d
import study136 as s
import train136


BATCHES = 2
STAGES = ('fallback', 'pre', 'candidates', 'features', 'tree', 'post', 'selector', 'extra')


def fallback(k, x, table):
    """Single-world 135 fallback, computing only the chosen completion."""
    if len(k) != 1:
        raise ValueError('Expected one world')
    paired, minority, info = d.ex.evidence(k, x)
    if info['eligible'][0] and not d.geometry135.statistics(paired, minority)['clustered'][0]:
        rate = d.table.rounded(d.table.Q*info['minority'], info['pairs'])
        return d.ex._complete(k, x, d.table.lookup(k, x, table), paired,
                              info['majority'][:, None, None], rate)
    return d.table.infer(k, x, table)[0] >= d.table.Q//2


def prepare(k0, x0, table):
    """Four-board summary available before seeing the fifth reply."""
    return d.public(k0, x0, d.candidates(k0, x0, table))


def choose(k, x, table, before, proxies, model):
    """Use only the main selector. Return the map, change flag, score and stage times."""
    if len(k) != 1:
        raise ValueError('Expected one world')
    start = perf_counter_ns()
    post = d.candidates(k, x, table)
    original, default = post[0][:, 0], post[0][:, 2]
    distinct = (original != default).any()
    ready = perf_counter_ns()
    if not distinct:
        return default, False, None, (ready-start, 0, 0)
    # Includes the withheld-sign checks and both imagined-map simulations.
    features = d.after(k, x, table, post, before, proxies)
    if list(features) != model['full']:
        raise ValueError('Feature schema changed')
    data = d.matrix(features)
    fitted = perf_counter_ns()
    score = int(s.trees.predict(model['selector'], data)[0])
    change = score > 0
    selected = original if change else default
    stop = perf_counter_ns()
    return selected, change, score, (ready-start, fitted-ready, stop-fitted)


def measure(args, model, order):
    k0, x0, k, x, proxies, table = args
    for arm in order:
        start = perf_counter_ns()
        if arm == 0:
            base = fallback(k, x, table)
            base_ns = perf_counter_ns()-start
        else:
            before = prepare(k0, x0, table)
            ready = perf_counter_ns()
            selected, change, score, stages = choose(k, x, table, before, proxies, model)
            stop = perf_counter_ns()
            pre_ns, post_ns, total_ns = ready-start, stop-ready, stop-start
    return (base, selected, change, score), (base_ns, pre_ns, *stages, post_ns,
                                             total_ns, total_ns-base_ns)


def medians(times):
    if not len(times):
        return None
    return dict(zip(STAGES, np.median(times, axis=0).tolist(), strict=True))


def benchmark(split, table, model):
    times, distinct, changes = [], [], 0
    digest = sha256()
    for i in range(BATCHES):
        e, proxies, codes = s.world.inputs(split, i)
        expected = s.evaluate(e, proxies, codes, table, model)
        k0, x0 = s.study130.calibration(e)
        *_, k, x = s.question(e, proxies, k0, x0, table, False)
        controls = d.candidates(k, x, table)[0]

        def args(j):
            row = slice(j, j+1)
            return (k0[row], x0[row], k[row], x[row], tuple(p[row] for p in proxies), table)

        # Warm both methods on a disagreement if available, then alternate order.
        measure(args(int(expected['distinct'].argmax())), model, (0, 1))
        for j in range(len(k)):
            outputs, elapsed = measure(args(j), model, (0, 1) if j % 2 == 0 else (1, 0))
            base, selected, change, score = outputs
            if (change != expected['change'][j]
                    or (score is not None) != expected['distinct'][j]
                    or (score is not None and score != expected['predictions'][j, 0])):
                raise ValueError('Decision differs from paired evaluation')
            np.testing.assert_array_equal(base[0], controls[j, 2])
            np.testing.assert_array_equal(selected[0], controls[j, 0 if change else 2])
            s.bridge131._hash(digest, k0[j], x0[j], k[j], x[j], base, selected)
            distinct.append(score is not None)
            changes += int(change)
            times.append(elapsed)
    a, used = np.asarray(times, np.int64), np.asarray(distinct, bool)
    return dict(n=len(times), distinct=sum(distinct), changes=changes, digest=digest.hexdigest(),
                median_ns=medians(a), distinct_median_ns=medians(a[used]),
                identical_median_ns=medians(a[~used]), timings_ns=times)


def run(out):
    table = train136.table()
    model, key = train136.load(out)
    measurements = {name: benchmark(name, table, model) for name in s.world.PILOT}
    return dict(study=136, device='cpu', python=platform.python_version(), numpy=np.__version__,
                machine=platform.machine(), max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                model_sha256=key, selector_sha256=train136.digest(model['selector']),
                table_sha256=s.bridge131.TABLE_SHA, batches=BATCHES, batch=s.world.BATCH,
                roots={name: s.world.ROOTS[name] for name in s.world.PILOT}, stages=STAGES,
                measurements=measurements, scope=(
                    'Single-world practice completion, same five readings. Fallback is 135. '
                    'Selector includes the four-board summary (pre) and fifth-board completion '
                    '(post). On identical maps the additional features and tree are skipped. '
                    'Features include withheld signs and simulations using existing proxy draws. '
                    'Extra is selector minus fallback within each world. Excludes board choice, '
                    'input and proxy generation, readout, private rollout, budget allocation, '
                    'other learned heads, loading, scoring and equivalence checks.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path, nargs='?', default=Path('results/136-selector'))
    print(train136.encode(run(parser.parse_args().out)))
