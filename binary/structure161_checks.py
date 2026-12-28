"""Study 161 artificial-only tests, including 160's known negative control."""
from io import BytesIO
from random import Random

import distill158_data as data
from distill158_deploy import require
import distill159_inputs as inputs
import distill159_roles as roles
import distill159_score as old_score
import context160_maps as maps
import context160_operator as operator
import structure161_folds as folds


def source():
    n = 13721
    return inputs.synthetic_manifest(n), Random(16005).randbytes(n*4096)


def replay(stream, manifest):
    """Exact old fold-3 synthetic gain via the 160 C/D and 159 loss paths."""
    require(manifest.synthetic and isinstance(stream, BytesIO), 'artificial replay only')
    xs, ys, ids, tags = [], [], [], []
    for f in (0, 1, 2):
        raw = inputs._scoring_read(stream, manifest, f)
        xs.extend(data.addresses(data.masked(raw)))
        ys.extend(data.targets(raw))
        ids.extend(2*i+s for i in manifest.folds[f] for s in (0, 1))
        tags.extend([f]*(2*len(manifest.folds[f])))
    direct, _ = maps.direct(xs, ys, tags)
    counts = direct['R']
    support = [sum(counts.get(u, ())) for u in range(256)]
    groups, _ = maps.construct(direct['D'], support)
    d = roles._deploy(groups, counts, xs, ys)
    c, _ = maps.independent_c(xs, ys, ids, tags, 3)
    raw = inputs._scoring_read(stream, manifest, 3)
    target, test = data.targets(raw), data.addresses(data.masked(raw))
    totals = {}
    for key, (route, rows) in [('C', c), ('D', d)]:
        answers = [rows[route[u]] for u in test]
        arm, _ = old_score._arm(answers, target, [[0] for _ in manifest.folds[3]], 0)
        totals[key] = arm['total']
    gain = totals['D'] - totals['C']
    den = 6*len(test)*10**9
    require((2*gain*100000+den)//(2*den) == 539, '160 random replay mismatch')
    return dict(totals=totals, gain=[gain, den], rounded_per_100000=539, verified=True)


def _packed(rows):
    return b''.join(folds.deploy.ROW.pack(*r) for r in rows)


def isolation(source_bytes, manifest, directory, baseline):
    """For each evaluation fold change its hidden tiles, rerun only the
    artificial freeze and require its own forecasts to match byte for byte.
    The opposite fold's fresh table must actually respond to the change.
    """
    require(manifest.synthetic and len(source_bytes) == manifest.n*4096, 'artificial only')
    old = baseline[1]
    for f in folds.TEST:
        altered = bytearray(source_bytes)
        for i in manifest.folds[f]:
            at = i*4096
            altered[at:at+4096] = data.masked(source_bytes[at:at+4096], invert=True)
        root = directory / f'change{f}'
        root.mkdir()
        with BytesIO(altered) as stream:
            blinded, changed, _, _, _ = folds.freeze(stream, manifest, root)
        del altered
        require(blinded == baseline[0], 'labels affected routes or side bits')
        for name in folds.TABLES:
            for k in folds.ARMS:
                for g in folds.TEST:
                    section = slice((g-2)*2*folds.COUNT, (g-1)*2*folds.COUNT)
                    same = _packed(old[name][k][section]) == _packed(changed[name][k][section])
                    require(same == (g == f or name != 'fresh'), 'readout isolation failure')


def checks(out):
    operator.checks()
    maps.checks()
    data.checks()
    inputs.checks()
    folds.deploy.checks(out/'storage')
    route = [0, 1, 2]+[3]*253
    x, y = [0, 0, 2, 5], [1, 1, 7, 2]
    rows, stats = folds._fill(route, 3, x, y)
    require(stats == dict(empty_groups=1, fallback_count_windows=1)
            and rows[1] == (1,)*16 and rows[0][1] == 3 and rows[2][7] == 2
            and rows[3][2] == 2 and sum(rows[3]) == 20, 'fallback or empty row')
    other = [2, 0, 1]+[3]*253
    relabeled, _ = folds._fill(other, 3, x, y)
    require(all(rows[a] == relabeled[b] for a, b in zip(route, other)), 'relabeling')
    # Fail closed on a wrong panel before making any predictor.
    for name, src in [('fresh', 2), ('reuse0', 1), ('reuse1', 0)]:
        try:
            folds._predict(out, name, 2, src, ([0]*5144, [0]*5144), {}, {}, b'', [0]*5144)
        except ValueError as err:
            require(str(err) == 'incorrect count panel', 'wrong panel guard')
        else:
            raise AssertionError('accepted a wrong panel')
    file = folds.seal(out/'invented.json', dict(k=4))
    try:
        folds.read((file[0], bytes(32)))
    except ValueError:
        return
    raise AssertionError('ignored a changed seal')
