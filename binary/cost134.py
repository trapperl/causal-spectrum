"""134. Time three single-world policies on matched 130 practice inputs."""
from hashlib import sha256
import json
from pathlib import Path
import platform
import resource
from time import perf_counter_ns

import numpy as np

import adapt134
from cost130 import forecast
import study133 as s


ARMS = ('uncertainty', 'combined', 'adaptive')
GROUPS = ('global', 'regional')
SECTIONS = ('ask', 'complete', 'forecast')
N, WARMUP = 64, 2
ROOT, FIRST = s.study130.ROOTS['pilot'], 1340


def cases():
    """Stratify outside the learner and clock. Keep generator order within strata."""
    out = {group: [] for group in GROUPS}
    index = FIRST
    while any(len(rows) < N+WARMUP for rows in out.values()):
        batch = s.study130.episode('pilot', index)
        relation = batch.labels[..., 0] ^ batch.labels[..., 1]
        constant = relation.all((1, 2)) | ~relation.any((1, 2))
        for group, mask in zip(GROUPS, (constant, ~constant), strict=True):
            rows = out[group]
            for j in np.flatnonzero(mask)[:N+WARMUP-len(rows)]:
                e = s.world.Episode(*(x[j:j+1] for x in
                                     (batch.labels, batch.boards, batch.bits, batch.start, batch.commands)))
                rows.append((e, [ROOT, index, 3, int(j)]))
        index += 1
    return out


def measure(e, table, policy, seed):
    """Time only observation, selection, completion and the self-fed forecast."""
    rng = np.random.default_rng(seed)
    board, bit = e.boards[:, :4], e.bits[:, :4]
    y = s.motion.step_np(board, e.labels[:, None], bit)
    start = perf_counter_ns()
    k, x = s.study130.observe(board, y, bit)
    known, positive = k.any(1), x.any(1)
    b, q = adapt134.question(known, positive, table, policy, rng)
    ask = perf_counter_ns()-start
    reply = s.motion.step_np(q, e.labels, b)
    start = perf_counter_ns()
    extra, obs = s.study130.observe(q, reply, b)
    p = s.table130.infer(known | extra, positive | obs, table)[0]
    links = p >= s.table130.Q//2
    complete = perf_counter_ns()-start
    start = perf_counter_ns()
    endpoint = forecast(e.start, e.commands, links)
    rollout = perf_counter_ns()-start
    if ((extra & known).any() or extra.sum() != s.world.GRAINS
            or (links[known | extra] != e.labels[known | extra]).any()
            or endpoint.sum() != s.world.GRAINS):
        raise ValueError('Invalid observation or forecast')
    return (ask, complete, rollout), (b, q, links, endpoint)


def summarize(group, times, count, digest):
    ms = {k: t.sum(1)/1e6 for k, t in times.items()}
    policies = {}
    for k, t in times.items():
        policies[k] = dict(median_ms=float(np.median(ms[k])),
                           mean_ms=dict(zip(SECTIONS, (t.mean(0)/1e6).tolist(), strict=True)),
                           worlds_per_s=float(N*1e9/t.sum()), total_ns=t.sum(1).tolist())
    paired = {k: dict(median_extra_ms=float(np.median(ms['adaptive']-ms[k])),
                      median_ratio=float(np.median(ms['adaptive']/ms[k]))) for k in ARMS[:2]}
    return dict(group=group, cases=N, adaptive_used_uncertainty=count,
                inputs_and_predictions_sha256=digest.hexdigest(),
                policies=policies, adaptive_vs=paired)


def run():
    table = s.bridge131.load_table()
    inputs = cases()
    times = {g: {k: np.empty((N, 3), np.int64) for k in ARMS} for g in GROUPS}
    counts = dict.fromkeys(GROUPS, 0)
    digests = {g: sha256() for g in GROUPS}
    for i in range(-WARMUP, N):
        for g in GROUPS[::(-1 if i % 2 else 1)]:
            e, seed = inputs[g][i+WARMUP]
            known, positive = s.study130.calibration(e)
            pairs = known[0].all(-1)
            observed = (positive[0, ..., 0] ^ positive[0, ..., 1])[pairs]
            use_u = observed.size >= 16 and (observed.all() or not observed.any())
            if i >= 0:
                counts[g] += int(use_u)
            s.bridge131._hash(digests[g], e.labels, e.boards, e.bits, e.start, e.commands)
            outputs = {}
            j = (i+GROUPS.index(g)) % len(ARMS)
            for k in ARMS[j:]+ARMS[:j]:
                elapsed, outputs[k] = measure(e, table, k, seed)
                if i >= 0:
                    times[g][k][i] = elapsed
                s.bridge131._hash(digests[g], *outputs[k])
            expected = outputs['uncertainty' if use_u else 'combined']
            if any(not np.array_equal(a, b) for a, b in zip(outputs['adaptive'], expected, strict=True)):
                raise ValueError('Adaptive question or forecast differed from its selected policy')
    results = [summarize(g, times[g], counts[g], digests[g]) for g in GROUPS]
    return dict(study=134, device='cpu', machine=platform.machine(), system=platform.system(),
                python=platform.python_version(), numpy=np.__version__, proxies=adapt134.PROXIES,
                max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                table_sha256=s.bridge131.TABLE_SHA, source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                selector_sha256=sha256(Path(adapt134.__file__).read_bytes()).hexdigest(),
                practice_root=ROOT, first_batch=FIRST, warmup_per_group=WARMUP, measurements=results,
                scope='130 pilot inputs. One world at a time with rotating policy order. Includes '
                      'reading, choice with any proxy draws and simulation, completion and 16-step '
                      'forecast. Excludes real world generation, stratification, model loading, '
                      'RNG setup, simulator replies, scoring, checks and hashing.')


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
