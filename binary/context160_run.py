"""160. Fixed artificial checks, exact 159 replay, then one sealed main study."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import platform
from random import Random
import resource
import subprocess
import sys
from time import perf_counter_ns as clock

import distill158_data as data
import distill158_deploy as base
from distill158_deploy import require
from distill158_run import peak, save, visible_checked
import distill159_deploy as deploy
import distill159_inputs as inputs

import context160_gate as gate
import context160_maps as maps
import context160_operator as context
import context160_score as score
import context160_teacher as teacher

SOURCE = Path(__file__).resolve().parent
MAIN = (0, 1, 2)
N_FAKE = 13721  # Same number of representatives, four folds and bank sizes as 159.
SEEDS = dict(split=15801, order=15802, artificial=16005, collision_base=16030,
             bootstrap_base=16010, shuffle_base=160000,
             shuffle_fold_step=1000, shuffle_offsets=dict(N=100, Z=200, Y=300),
             repetitions=[0, 1, 2, 3])


def train(stream, manifest, fold):
    start = clock()
    indices, others, calls = inputs._plan(manifest, fold)
    ids = [2*i+s for i in indices for s in (0, 1)]
    folds = [f for f in others for i in manifest.folds[f] for s in (0, 1)]
    raw = inputs._read(stream, manifest, fold, indices, True)
    # Make the standalone student first. No outer word or teacher list is
    # computed until this path has returned its map and its actual-count rows.
    addresses, actual = data.addresses(data.masked(raw)), data.targets(raw)
    independent, cost = maps.independent_c(addresses, actual, ids, folds, fold)
    _, words, checked = visible_checked(raw)
    require(checked == addresses and len(ids) == len(actual) == len(folds), 'input alignment')
    del raw
    t = clock()
    profiles, empty = maps.direct(addresses, actual, folds)
    direct_ns = clock() - t
    t = clock()
    smooth, op = context.profiles(addresses, actual, ids, folds, fold)
    context_ns = clock() - t
    require(op['own_weight_checks'] == op['bank_query_patterns'] and
            op['query_contexts'] == len(ids)*70, 'context coverage')
    t = clock()
    wide, donor = teacher.profiles(words, addresses, actual, ids, folds, fold, manifest.order)
    teacher_ns = clock()-t
    require(donor['comparisons'] == 6 * sum(len(q)*len(b) for q, b in calls),
            'neighbor search coverage')
    t = clock()
    models, audit = maps.fit({**profiles, **smooth, **wide}, addresses, actual, independent)
    map_ns = clock()-t
    require(set(models) == set(maps.ARMS), 'model inventory')
    cost['teacher_profile_ns'] = donor['T_ns']
    cost['teacher_grouping_ns'] = audit['profiles']['T']['grouping_ns']
    timing = dict(direct=direct_ns, contexts=context_ns, teacher=teacher_ns, maps=map_ns,
                  training=clock()-start)
    audit.update(fitting_folds=others, training_windows=len(ids), B8_prior_windows=empty,
                 operator=op, donors=donor, standalone=cost)
    return models, independent, audit, timing


def predict(directory, models, independent, masked, addresses):
    # Preserve 159's exact writer and identical metadata for every matched arm.
    # A temporary subdirectory keeps its original 'mean' format name local.
    staging = directory / 'write'
    staging.mkdir()
    storage = {}
    for name, model in {**models, 'independent': independent}.items():
        fmt = 'U' if name == 'U' else 'mean'
        storage[name] = deploy.store(staging, fmt, model)
        (staging / fmt).rename(directory / name)
    require(all(storage[k]['payload'] == 1344 for k in maps.MATCHED)
            and len({(directory/k/'format.json').read_bytes() for k in maps.MATCHED}) == 1,
            'unequal deployment budget')
    for file in ('model.bin', 'format.json'):
        require((directory/'C'/file).read_bytes() == (directory/'independent'/file).read_bytes(),
                'C model bytes changed')
    forecasts, inference = base.measure(directory, maps.ARMS, masked)
    alternate = data.masked(masked, invert=True)
    routes = {}
    for name, (route, rows) in models.items():
        routes[name] = [route[u] for u in addresses]
        require([tuple(rows[i]) for i in routes[name]] == forecasts[name] ==
                base.restore(directory/name)(alternate), 'hidden pixel or serialization mismatch')
    encode = deploy.ROW.pack
    standalone = base.restore(directory/'independent')(masked)
    require(b''.join(encode(*r) for r in forecasts['C']) == b''.join(encode(*r) for r in standalone),
            'independent C forecast bytes changed')
    return forecasts, routes, storage, inference


def freeze(stream, manifest, fold, directory):
    directory.mkdir()
    models, independent, audit, timing = train(stream, manifest, fold)
    start = clock()
    masked, addresses = inputs.evaluation(stream, manifest, fold)
    require(len(addresses) == 2 * len(manifest.folds[fold]), 'wrong evaluation size')
    forecasts, routes, storage, inference = predict(directory, models, independent, masked, addresses)
    timing['inference'] = clock()-start
    audit['independent_C_verified'] = True
    audit['fallback_windows'] = sum(i == len(models['C'][1])-1 for i in routes['C'])
    start = clock()
    path = directory / 'forecasts.private.json'
    save(path, dict(fold=fold, predictions=forecasts, routes=routes))
    digest = sha256(path.read_bytes()).digest()
    timing['seal'] = clock()-start
    details = dict(fold=fold, synthetic=manifest.synthetic, training_originals=audit['training_windows']//2,
                   forecasts_frozen=True, diagnostics=audit, storage=storage,
                   inference=inference, elapsed_ns=timing)
    return path, digest, details


def evaluate(stream, manifest, state, target):
    path, digest, record = state
    packet = path.read_bytes()
    require(sha256(packet).digest() == digest, 'changed forecast file')
    saved = json.loads(packet)
    fold = record['fold']
    require(saved['fold'] == fold and record['forecasts_frozen'], 'wrong sealed fold')
    result = score.score(saved['predictions'], inputs.truth(stream, manifest, fold), fold=fold,
                         routes=saved['routes'], budget_ok=record['diagnostics']['budget_ok'])
    require(result['originals'] == len(manifest.folds[fold]), 'score coverage')
    record.update(gate=gate.verify(result, target, fold), scores=result,
                  headline=result['headline'], warnings=result['warnings'], peak_rss_kib=peak())
    return record


def replay(stream, manifest, out, header, target):
    print(out.name, 'replaying 159 on fold 3', flush=True)
    frozen = freeze(stream, manifest, 3, out / 'fold3')
    record = evaluate(stream, manifest, frozen, target)
    record.update(header)
    path = out / 'replay.json'
    save(path, record)
    saved = json.loads(path.read_bytes())
    require(saved == json.loads(json.dumps(record)) and saved['fold'] == 3
            and saved['gate'] == gate.verify(saved['scores'], target, 3), 'replay seal')
    print('Verified replay', json.dumps(saved['headline']), 'warnings',
          json.dumps(saved['warnings']), flush=True)
    return saved


def study(stream, manifest, out, header, targets):
    start = clock()
    out.mkdir()
    saved = replay(stream, manifest, out, header, targets[3])
    # All three separate fits must have sealed their forecasts before we
    # expose even the first held-out outcome to the scoring function.
    states = []
    for fold in MAIN:
        print('Freezing fold', fold, flush=True)
        states.append(freeze(stream, manifest, fold, out / f'fold{fold}'))
    require(tuple(s[2]['fold'] for s in states) == MAIN and
            all(sha256(p.read_bytes()).digest() == d for p, d, _ in states), 'main barrier')
    print('Three rotations sealed, scoring', flush=True)
    rotations = [evaluate(stream, manifest, s, targets[s[2]['fold']]) for s in states]
    pooled = score.aggregate([r['scores'] for r in rotations])
    require(pooled['originals'] == sum(len(manifest.folds[f]) for f in MAIN)
            and (manifest.synthetic or pooled['originals'] == 7718), 'pooled coverage')
    check = gate.verify(pooled, targets['pooled'], 'pooled')
    identical = sorted(set.intersection(*(set(map(tuple, r['diagnostics']['identical_maps']))
                                           for r in rotations)))
    for a, b in identical:
        require(all(pooled['arms'][a][k] == pooled['arms'][b][k] for k in gate.FIELDS),
                'identical partitions scored differently')
    require(json.loads((out/'replay.json').read_bytes()) == saved, 'replay changed')
    summary = dict(header, headline=pooled['headline'], warnings=pooled['warnings'],
                   synthetic=manifest.synthetic, replay_verified=True, rotations=rotations,
                   identical_all_rotations=identical, pooled_gate=check, pooled=pooled,
                   elapsed_ns=clock()-start, peak_rss_kib=peak())
    save(out / 'summary.json', summary)
    require(sum((out/p).stat().st_size for p in ('summary.json', 'replay.json')) < 990000,
            'aggregate output budget')
    return dict(study_ns=summary['elapsed_ns'], peak_rss_kib=peak(), originals=pooled['originals'],
                headline=pooled['headline'], warnings=pooled['warnings'])


def prepare(out, revision):
    require(sys.version_info[:2] == (3, 12), 'Python 3.12 required')
    flags = ['-std=c++17', '-O3', '-march=native', '-DNDEBUG', '-fPIC', '-shared']
    kernel = out / 'kernels.so'
    sources = ['distill158_native.cpp', 'context160_neighbors.cpp', 'context160_boot.cpp']
    subprocess.run(['g++', *flags, *(str(SOURCE / s) for s in sources), '-o', str(kernel)], check=True)
    for module in (data, teacher, score):
        module.load(kernel)
    require(set(maps.ARMS) == set(score.ARMS), 'inconsistent arm list')
    data.checks()
    inputs.checks()
    maps.checks()
    teacher.checks()
    context.checks()
    deploy.checks(out / 'deployment')
    score.checks()
    gate.checks()
    print('Artificial unit, isolation and negative checks passed.', flush=True)
    return dict(revision=revision, reference_revision=gate.REV159, seeds=SEEDS,
                cpu_threads=1, flags=flags, python=platform.python_version(),
                compiler=subprocess.check_output(['g++', '-dumpfullversion'], text=True).strip(),
                settings=dict(roles=16, k=31, keep=4, contexts=70, pseudocount=1,
                              unit=10**9, bootstrap=42000, primary_rank=41650,
                              absolute_rank=41900, gain_units=10**6, tolerance_units=2*10**6))


def projection(record, elapsed):
    """One full-size artificial replay. Charge each component exactly once."""
    sizes = (2573, 2573, 2572, 2572)
    t, audit = record['elapsed_ns'], record['diagnostics']
    op = audit['operator']
    require(audit['supported'] == 256 and op['bank_query_patterns'] == 3*256 and
            audit['training_windows'] == 15436 and record['scores']['originals'] == 2572,
            'artificial timing coverage')
    # Fit folds in the replay are the three largest. Charge no less than
    # this workload on any rotation for lookup tables and address shuffles.
    def comparisons(f):
        fit = [2*n for g, n in enumerate(sizes) if g != f]
        return 6*sum(n*(sum(fit)-n) for n in fit)

    searches = audit['donors']['search_ns']
    require(comparisons(3) == audit['donors']['comparisons'], 'projection search work')
    prof = audit['profiles']
    builds = {k: a['grouping_ns'] for k, a in prof.items()}
    builds['independent_C'] = audit['standalone']['grouping_ns']
    require(len(builds) == len(maps.MATCHED)+2, 'missing grouping timings')
    parts = dict(neighbors=searches, direct=t['direct'], contexts=t['contexts'],
                 independent_profiles=audit['standalone']['profile_ns'],
                 other_teacher_work=t['teacher']-searches, clustering=sum(builds.values()),
                 inference=t['inference'], **record['scores']['elapsed_ns'])
    parts['other'] = elapsed - sum(parts.values())
    require(min(parts.values()) >= 0, 'overlapping timing charges')
    # Resampling uses 42,000 draws and 9 paired columns at both sizes.
    est = {k: v*4 for k, v in parts.items()}
    est['neighbors'] = (searches*sum(map(comparisons, range(4))) + comparisons(3)-1)//comparisons(3)
    for key in ('scoring', 'resampling', 'inference', 'other'):
        est[key] = (parts[key]*sum(sizes) + sizes[3]-1)//sizes[3]
    est['setup'] = 60*10**9
    est['headroom'] = sum(est.values())//2
    return dict(artificial_parts_ns=parts, projected_ns=est, estimated_private_ns=sum(est.values()),
                grouping_per_fit_ns=builds, fits_by_profile={k: 4 for k in builds},
                profile_bits={k: v['profile_bits'] for k, v in prof.items()},
                fit_windows=audit['training_windows'], bank_query_keys=op['bank_query_patterns'],
                neighbor_comparisons=list(map(comparisons, range(4))),
                paired_columns=9, draws_per_fold=42000, score_originals=list(sizes))


def disk(out):
    return sum(p.stat().st_size for p in out.rglob('*') if p.is_file())


def smoke(out, header, start):
    fake = inputs.synthetic_manifest(N_FAKE)
    root = out / 'synthetic'
    root.mkdir()
    with BytesIO(Random(SEEDS['artificial']).randbytes(fake.n*4096)) as stream:
        expected = gate.artificial(stream, fake)
        t = clock()
        record = replay(stream, fake, root, header, expected)
        estimate = projection(record, clock()-t)
    # Same forecast lengths as the real replay. Budget additional room for
    # wider decimal counts, three main rotations and both summary files.
    estimate.update(synthetic=True, peak_rss_kib=peak(), elapsed_ns=clock()-start,
                    projected_aggregate_bytes=5*(root/'replay.json').stat().st_size+65536,
                    compiler_peak_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                    projected_disk_bytes=disk(out)+6*disk(root)+2*1024**2)
    save(out / 'smoke.json', estimate)
    print('Component estimates (ns)', json.dumps(estimate['projected_ns']), flush=True)
    require(max(estimate['compiler_peak_kib'], 2*peak()) < 2*1024**2 and
            estimate['projected_aggregate_bytes'] < 990000 and
            estimate['projected_disk_bytes'] < 200*1024**2 and
            clock()-start + estimate['estimated_private_ns'] <= 1700*10**9,
            'resource estimate exceeds limit')
    return estimate


def identity(stream):
    s = os.fstat(stream.fileno())
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', required=True, choices=['smoke', 'staged'])
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--revision', default='development')
    parser.add_argument('--data', type=Path, default=Path('binary/animals/faces/train.x'))
    parser.add_argument('--manifest', type=Path,
                        default=Path('runs/158-distillation/job/private/membership.private.json'))
    args = parser.parse_args()
    start = clock()
    os.umask(0o077)
    out = args.out
    require(out.resolve().is_relative_to(Path('runs').resolve()), 'output outside runs')
    if args.mode == 'staged':
        sha = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
        require(len(sha) == 40 and args.revision == sha, 'revision mismatch')
        require(not subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no']),
                'tracked changes')
        require(args.data.parts[-4:] == ('binary', 'animals', 'faces', 'train.x')
                and args.manifest.name == 'membership.private.json', 'expected 158 inputs')
    out.mkdir(parents=True)
    header = prepare(out, args.revision)
    estimate = smoke(out, header, start)
    if args.mode == 'smoke':
        return
    # Sole private path. No digest or sequential scan of the cut.
    header.update(projection=estimate)
    refs = gate.published()
    manifest = inputs.load_manifest(args.manifest)
    require(not manifest.synthetic, 'private manifest required')
    with args.data.open('rb', buffering=0) as stream:
        before = identity(stream)
        require(before[2] == 13730*4096, 'wrong training cut size')
        result = study(stream, manifest, out/'private', header, refs)
        require(identity(stream) == before, 'training cut changed')
    result.update(total_ns=clock()-start, disk_bytes_before_marker=disk(out))
    require(result['disk_bytes_before_marker'] < 200*1024**2-65536 and
            result['total_ns'] < 1740*10**9 and peak() < 2*1024**2, 'resource limit')
    save(out / 'complete.json', result)
    print('Completed 160', json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
