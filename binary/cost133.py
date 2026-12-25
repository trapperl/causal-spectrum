"""133. Post-study paired CPU timings for one policy at a time on practice inputs."""
from hashlib import sha256
import json
from pathlib import Path
import platform
import resource
from time import perf_counter_ns

import numpy as np

from cost130 import forecast
import study133 as s


ARMS = ('uncertainty', 'combined')
SECTIONS = ('ask', 'complete', 'forecast')
WARMUP = 2


def measure(e, table, index, policy, digest):
    """Time the learner, including independent draws for combined's imagined paths."""
    clock = perf_counter_ns
    board, bit = e.boards[:, :4], e.bits[:, :4]
    y = s.motion.step_np(board, e.labels[:, None], bit)
    start = clock()
    k, x = s.study130.observe(board, y, bit)
    known, positive = k.any(1), x.any(1)
    prior = s.table130.infer(known, positive, table)[0]
    weights = s.table130.utility(prior)
    if policy == 'combined':
        rng = np.random.default_rng([s.study130.ROOTS['stress'], index, 3])
        proxies = s.world._forecasts(rng, (len(known), s.PROXIES))
        weights *= s.influence133.signals(prior >= s.table130.Q//2, *proxies)[2]
    b, q, _ = s.forest130.design(~known, weights)
    ask = clock()-start
    reply = s.motion.step_np(q, e.labels, b)
    start = clock()
    extra, obs = s.study130.observe(q, reply, b)
    p = s.table130.infer(known | extra, positive | obs, table)[0]
    links = p >= s.table130.Q//2
    complete = clock()-start
    start = clock()
    endpoint = forecast(e.start, e.commands, links)
    rollout = clock()-start
    if ((extra & known).any() or (extra.sum((1, 2, 3)) != s.world.GRAINS).any()
            or (links[known | extra] != e.labels[known | extra]).any()
            or (endpoint.sum((1, 2)) != s.world.GRAINS).any()):
        raise ValueError('Invalid observation or forecast')
    s.bridge131._hash(digest, b, q, links, endpoint)
    return ask, complete, rollout


def benchmark(table, batch, steps):
    # Use the same practice generator as cost130. Swap the order every pair.
    digest = sha256()
    times = {policy: np.empty((steps, 3), np.int64) for policy in ARMS}
    for i in range(-WARMUP, steps):
        index = 600+i
        e = s.study130.episode('stress', index, batch)
        s.bridge131._hash(digest, e.labels, e.boards, e.bits, e.start, e.commands)
        for policy in (ARMS[::-1] if i % 2 else ARMS):
            values = measure(e, table, index, policy, digest)
            if i >= 0:
                times[policy][i] = values
    ms = {k: t.sum(1)/1e6 for k, t in times.items()}
    paired = ms['combined']-ms['uncertainty']
    result = {}
    for policy, t in times.items():
        result[policy] = dict(median_batch_ms=float(np.median(ms[policy])),
                              mean_per_world_ms=dict(zip(SECTIONS, (t.mean(0)/batch/1e6).tolist())),
                              worlds_per_s=float(batch*steps*1e9/t.sum()),
                              batch_ns=t.sum(1).tolist())
    return dict(batch=batch, pairs=steps, first_measured_index=600,
                warmup_pairs=WARMUP, inputs_and_predictions_sha256=digest.hexdigest(),
                median_paired_extra_batch_ms=float(np.median(paired)),
                median_paired_ratio=float(np.median(ms['combined']/ms['uncertainty'])),
                policies=result)


def run():
    table = s.bridge131.load_table()
    results = [benchmark(table, batch, n) for batch, n in ((1, 64), (32, 12))]
    return dict(study=133, device='cpu', machine=platform.machine(), system=platform.system(),
                python=platform.python_version(), numpy=np.__version__, proxies=s.PROXIES,
                max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                table_sha256=s.bridge131.TABLE_SHA, source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                root=s.study130.ROOTS['stress'], measurements=results,
                scope='130 stress practice only. Includes reading, selection, completion and 16-step '
                      'forecast. Combined includes proxy generation and simulation. Excludes real '
                      'input generation, simulator replies, scoring, hashing and model loading.')


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
