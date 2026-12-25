"""Practice-only cost of ranking a group from calibration and proposed boards."""
from pathlib import Path
import platform
import statistics
import time

import numpy as np

import run138
import study138 as s
import train138 as train

ARMS = ('disagreement', 'learned', 'joint', 'augmented')


def choose(name, k, x, cmd, board, table, old, models):
    """Evaluate only the named ranking. Return the three nested masks."""
    if name == 'disagreement':
        coupled, direct = s.a.table130.infer(k, x, table)
        score = s.a.decide136.total(np.abs(coupled-direct)*~k)
    elif name == 'joint':
        score = s.value138.scores(k, x, table, cmd, board)[1]
    elif name in ('learned', 'augmented'):
        pre = s.a.decide136.candidates(k, x, table)
        features = s.a.decide136.public(k, x, pre)
        model = old['ask']
        if name == 'augmented':
            direct, joint = s.value138.scores(k, x, table, cmd, board)
            extra = np.stack([direct, joint-direct, joint])//s.DIVISOR
            features.update(zip(s.EXTRA, extra, strict=True))
            model = models[name]
        score = s.trees136.predict(model, s.a.decide136.matrix(features))
    else:
        raise ValueError('Unknown allocation rule')
    return s.a.allocate(score[None])[0][:, 0]


def benchmark():
    table, old, models, key = train.load(train.OUT)
    records = []
    for name in run138.PILOT:
        for i in range(2):
            e, proxies = run138.inputs(run138.PILOT, name, i)
            k, x = s.a.study130.calibration(e)
            cmd, board, _, features, controls = s.prepare(k, x, proxies, table, old)
            use = s.rank(features, controls, models)[1]
            args = k, x, cmd, board, table, old, models
            # Warm up each path and check the exact choices before timing.
            for arm in ARMS:
                np.testing.assert_array_equal(choose(arm, *args), use[:, s.RULES.index(arm)])
            times = {arm: [] for arm in ARMS}
            for j in range(len(ARMS)):
                for arm in ARMS[j:]+ARMS[:j]:
                    start = time.process_time_ns()
                    masks = choose(arm, *args)
                    elapsed = time.process_time_ns()-start
                    np.testing.assert_array_equal(masks, use[:, s.RULES.index(arm)])
                    times[arm].append(elapsed)
            records.append(dict(stream=name, index=i, cpu_ns=times))

    def by_group(arm):
        return [statistics.median(r['cpu_ns'][arm]) for r in records]

    median = {arm: statistics.median(by_group(arm))/1e6 for arm in ARMS}
    overhead = statistics.median(a-b for a, b in zip(by_group('augmented'), by_group('learned'),
                                                     strict=True))/1e6
    cpu = platform.machine()
    info = Path('/proc/cpuinfo')
    if info.exists():
        cpu = next((line.split(':', 1)[1].strip() for line in info.read_text().splitlines()
                    if line.startswith('model name')), cpu)
    return dict(model_sha256=key, cpu=cpu, environment=train.t.environment({}, False),
                batch=s.a.N, median_cpu_ms=median, paired_extra_ms=overhead, practice=records)


if __name__ == '__main__':
    print(train.t.encode(benchmark()))
