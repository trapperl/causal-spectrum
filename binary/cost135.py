"""135. Single-strategy completion and ancillary CPU timings on practice data."""
from hashlib import sha256
import json
from pathlib import Path
import platform
import resource
from time import perf_counter_ns

import numpy as np

import except135 as rule
import geometry135
import study135 as s
import table130 as model


def original(k, x, table):
    return model.infer(k, x, table)[0] >= model.Q//2


def spatial(k, x, table):
    """Emit only the 135 spatial prediction. Run the graph only for eligible rows."""
    paired, minority, info = rule.evidence(k, x)
    use = info['eligible']
    if not use.any():
        return original(k, x, table)
    result = np.empty_like(k)
    if not use.all():
        result[~use] = original(k[~use], x[~use], table)
    p, m = paired[use], minority[use]
    cluster = geometry135.statistics(p, m)['clustered']
    keep = p.copy()
    if cluster.any():
        keep[cluster] |= rule.vicinity(m[cluster])
    rate = model.rounded(model.Q*info['minority'][use], info['pairs'][use])
    default = np.where(info['majority'][use], model.Q-rate, rate)
    z = model.lookup(k[use], x[use], table)
    z[..., 2] = np.where(keep, z[..., 2], default[:, None, None])
    result[use] = np.where(k[use], x[use], model.couple(z) >= model.Q//2)
    return result


def run():
    table = s.bridge131.load_table()
    rows = {}
    for name in s.world.PILOT:
        times = np.empty((128, 2), np.int64)
        digest = sha256()
        for i in range(4):
            e, proxy, _ = s.world.inputs(name, i)
            *_, k, x = s.observe(e, proxy, table)
            ref = rule.complete(k, x, table)[0][:, [0, 3]]
            np.testing.assert_array_equal(spatial(k, x, table), ref[:, 1])
            s.bridge131._hash(digest, k, x, ref)
            # One warm-up per strategy per batch. Alternate order within pairs.
            for fn in (original, spatial):
                fn(k[:1], x[:1], table)
            for j in range(32):
                args = k[j:j+1], x[j:j+1], table
                for idx in ((0, 1) if j % 2 else (1, 0)):
                    fn = (original, spatial)[idx]
                    start = perf_counter_ns()
                    predicted = fn(*args)
                    times[i*32+j, idx] = perf_counter_ns()-start
                    np.testing.assert_array_equal(predicted[0], ref[j, idx])
        rows[name] = dict(n=len(times), digest=digest.hexdigest(),
                          original_ms=float(np.median(times[:, 0])/1e6),
                          spatial_ms=float(np.median(times[:, 1])/1e6),
                          paired_extra_ms=float(np.median(times[:, 1]-times[:, 0])/1e6),
                          paired_ns=times.tolist())
    return dict(study=135, device='cpu', python=platform.python_version(), numpy=np.__version__,
                machine=platform.machine(), max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                table_sha256=s.bridge131.TABLE_SHA, measurements=rows,
                scope='Post-score, single-world completion only on five practice streams. '
                      'Excludes observation selection, readout, trajectory, scoring and assertions.')


if __name__ == '__main__':
    print(json.dumps(run(), separators=(',', ':'), sort_keys=True, allow_nan=False))
