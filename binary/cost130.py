"""Time only the full-forest CPU learner on separate practice batches after scoring."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import resource
from time import perf_counter_ns

import numpy as np

import run130
import study130 as s


def forecast(start, commands, links):
    x = start
    for b in commands.T:
        x = s.m.forecast_np(x, links, b)
    return x


def measure(e, table):
    """Exclude the simulator, scoring and generation from the three timed portions."""
    clock = perf_counter_ns
    board, bit = e.boards[:, :4], e.bits[:, :4]
    y = s.m.step_np(board, e.labels[:, None], bit)
    t = clock()
    k, x = s.observe(board, y, bit)
    known, positive = k.any(1), x.any(1)
    prior, _ = s.model.infer(known, positive, table)
    b, q, _ = s.solver.design(~known, s.model.utility(prior))
    ask = clock()-t
    y = s.m.step_np(q, e.labels, b)
    t = clock()
    extra, obs = s.observe(q, y, b)
    p, _ = s.model.infer(known | extra, positive | obs, table)
    links = p >= s.model.Q//2
    complete = clock()-t
    t = clock()
    endpoint = forecast(e.start, e.commands, links)
    rollout = clock()-t
    if ((extra & known).any() or (links[known | extra] != e.labels[known | extra]).any()
            or (endpoint.sum((1, 2)) != 144).any()):
        raise ValueError('Invalid forecast or observation')
    return np.array([ask, complete, rollout], dtype=np.int64)


def run(path):
    table = run130.load(path)
    if sha256(table.tobytes()).hexdigest() != json.loads(
            (path.parent/'summary.json').read_bytes())['result']['table_sha256']:
        raise ValueError('Unexpected weights')
    result = []
    for batch, steps in ((1, 128), (64, 16)):
        for i in (0, 1, 2):
            measure(s.episode('stress', 500+i, batch), table)
        times = np.stack([measure(s.episode('stress', 600+i, batch), table) for i in range(steps)])
        result.append(dict(batch=batch, batches=steps, median_batch_ms=float(np.median(times.sum(1))/1e6),
                           mean_per_world_ms=dict(zip(('ask', 'complete', 'forecast'),
                                                       (times.mean(0)/batch/1e6).tolist(), strict=True)),
                           worlds_per_s=float(batch*steps*1e9/times.sum())))
    return dict(measurements=result, max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                python=platform.python_version(), numpy=np.__version__, machine=platform.machine(),
                scope='CPU, three timed sections, stress practice only')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model', type=Path)
    print(json.dumps(run(parser.parse_args().model), indent=2))
