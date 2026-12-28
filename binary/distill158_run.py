"""158. Synthetic development gate, fit-only rehearsal, then one locked test.

Run through the pinned request. No standalone confirmation entry point.
"""

import argparse
from collections import Counter
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import random
import resource
import subprocess
from time import perf_counter_ns as clock

import distill158_data as data
import distill158_deploy as deploy
from distill158_deploy import require
import distill158_roles as roles
import distill158_score as scorer

N = 13730
SMOKE_N = 4096
PHOTO = 4096
SEEDS = dict(split=15801, bank=15802, shuffle=15803, paired=15804, synthetic=15805)
ARMS = ('teacher', 'protect', 'mean', 'ward', 'U', 'direct_protect',
        'direct_ward', 'fixed', 'shuffle', 'blend', 'prior')


def save(path, obj):
    # Exclusive creation. Sync the record before permitting any dependent step.
    with path.open('x') as f:
        json.dump(obj, f, sort_keys=True, separators=(',', ':'), allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    path.chmod(0o400)


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def split(stream, n, links, out):
    # Only this label-free grouping pass sees all sources before the split.
    raw = stream.read()
    require(len(raw) == n * PHOTO, 'wrong number of 64x64 uint8 photos')
    component = data.groups(raw, links)
    require(len(component) == n and all(0 <= x <= i and component[x] == x
                                        for i, x in enumerate(component)), 'components')
    reps = sorted(set(component))
    random.Random(SEEDS['split']).shuffle(reps)
    k = 3 * len(reps) // 4
    fit, hold = reps[:k], reps[k:]
    folds = [fit[j::4] for j in range(4)]
    require(len(set(fit) | set(hold)) == len(reps) and set(fit).isdisjoint(hold), 'split')
    order = [2 * i + side for i in fit for side in (0, 1)]
    random.Random(SEEDS['bank']).shuffle(order)
    sizes = Counter(Counter(component).values())
    public = dict(originals=n, excluded=n-len(reps), representatives=len(reps),
                  known_links=len(links), component_size_histogram={str(k): v for k, v in sizes.items()},
                  fit_folds=list(map(len, folds)), confirmation=len(hold))
    save(out / 'membership.private.json',
         dict(component=component, links=links, folds=folds, confirmation=hold,
              order=order, source_digest=hashlib.sha256(raw).hexdigest()))
    save(out / 'coverage.json', public)
    return folds, hold, order, public


def read_photos(stream, indices):
    photos = []
    for i in indices:
        stream.seek(i * PHOTO)
        photos.append(stream.read(PHOTO))
    require(all(len(x) == PHOTO for x in photos), 'short image read')
    return b''.join(photos)


def visible_checked(raw):
    masked = data.masked(raw)
    words, addr = data.visible(masked)
    perturbed = data.masked(raw, invert=True)
    require((words, addr) == data.visible(perturbed) == data.visible(raw)
            and words == data.words(masked) == data.words(perturbed) == data.words(raw)
            and addr == data.addresses(masked) == data.addresses(perturbed)
            == data.addresses(raw), 'hidden pixels affect query or route')
    # The deployable functions take only these visible inputs. A deterministic
    # predictor with identical query bytes has identical joint and pair forecasts.
    return masked, words, addr


def plan(folds, test, order):
    train = [i for fold in folds for i in fold]
    require(len(folds) in (3, 4) and all(folds), 'empty or missing fold')
    require(len(set(train + test)) == len(train) + len(test), 'overlapping originals')
    ids = [2 * i + side for i in train for side in (0, 1)]
    local = {w: j for j, w in enumerate(ids)}
    ref = [local[w] for w in order if w in local]
    require(sorted(ref) == list(range(len(ids))), 'bank coverage')
    calls = []
    for fold in folds:
        q = [local[2 * i + s] for i in fold for s in (0, 1)]
        excluded = {j // 2 for j in q}
        bank = [j for j in ref if j // 2 not in excluded]
        require(len(bank) >= 31 and len(bank) + len(q) == len(ids)
                and not excluded.intersection(j // 2 for j in bank), 'teacher contamination')
        calls.append((q, bank))
    return train, ref, calls


def build(stream, folds, test, order, directory):
    t = clock()
    train, ref, calls = plan(folds, test, order)
    raw = read_photos(stream, train)
    _, words, addr = visible_checked(raw)
    actual = data.targets(raw)
    take = lambda a, ix: [a[i] for i in ix]
    storage = {'teacher': deploy.store_bank(directory, take(words, ref), take(actual, ref))}
    bank_ns = clock() - t
    t = clock()
    soft = [None] * len(words)
    for q, bank in calls:
        answers = data.nearest(take(words, bank), take(actual, bank), take(words, q))
        for j, row in zip(q, answers, strict=True):
            require(soft[j] is None and sum(row) == 47, 'teacher exposure')
            soft[j] = row
    require(all(soft), 'missing out-of-fold prediction')
    oof_ns = clock() - t
    t = clock()
    # The single cache goes to all teacher-trained arms. Direct builders use actual.
    models, diagnostics = roles.fit(addr, soft, actual)
    require(set(models) == set(ARMS[1:]), 'missing control')
    private = diagnostics.pop('_private')
    freq = Counter(addr)
    support = [freq[i] for i in range(256)]
    require(support == list(private['support']), 'spelling weights')
    for name, model in models.items():
        storage[name] = deploy.store_table(directory, name, model)
    student_ns = clock() - t
    save(directory / 'fit.private.json', dict(cache=soft, traces=private))
    details = dict(training_originals=len(train), oof_queries=len(soft),
                   bank_windows_by_fold=[len(b) for _, b in calls],
                   teacher_min_bytes=(36 * len(ref) + 7) // 8,
                   storage=storage, diagnostics=diagnostics,
                   elapsed_ns=dict(prepare_bank=bank_ns, out_of_fold=oof_ns,
                                   student_fit_and_write=student_ns))
    return models, support, details


def r1(details):
    """The 0.001 target serves as the fixed scale for the power warning."""
    s = details['scores']
    scale = s['den'] * s['unit']
    changes = details['diagnostics']['changed_pairs']
    ties = sorted(k for k, v in changes.items() if v == 0)
    return dict(changed_pairs=changes, no_test=ties, originals=s['originals'],
                common_denominator=scale, r=s['r'], two_r=s['two_r'],
                margin=scale // 1000, likely_inconclusive_at_margin=(s['two_r'] * 1000 >= scale),
                note='Gain must strictly exceed 2r for a positive lower bound. No tuning.')


def stage(stream, folds, test, order, out, header, rehearsal, ties=()):
    out.mkdir()
    models, support, details = build(stream, folds, test, order, out)
    # No more fitting. Use new predictors restored from disk. Keep true outcomes
    # out of the predictors even on the masked-pixel invariance check.
    raw = read_photos(stream, test)
    covered, _, addr = visible_checked(raw)
    t = clock()
    predictions, timing = deploy.measure(out, ARMS, covered)
    details['elapsed_ns']['inference_including_warmup_and_load'] = clock() - t
    for name, (route, rows) in models.items():
        require(predictions[name] == [rows[route[u]] for u in addr],
                'serialized student differs from fit')
    perturbed = data.masked(raw, invert=True)
    for name in ARMS:
        require(deploy.restore(out / name)(perturbed) == predictions[name],
                'hidden pixels affect forecast')
    del models, perturbed, covered
    # Seal joint predictions for all arms before extracting any scoring labels.
    predictions = {k: tuple(tuple(row) for row in v) for k, v in predictions.items()}
    save(out / 'predictions.private.json', predictions)
    actual = data.targets(raw)
    del raw
    n_u = [support[u] for u in addr]
    t = clock()
    scores = scorer.score(predictions, actual,
                          partition_changes=details['diagnostics']['changed_pairs'],
                          support=n_u, low_n=10,
                          payload_bytes={k: v['total'] for k, v in details['storage'].items()},
                          time_ns={k: sorted(v)[3] for k, v in timing['passes_ns'].items()},
                          standalone=True, rehearsal=rehearsal, rehearsal_ties=ties)
    details['elapsed_ns']['score_and_bootstrap'] = clock() - t
    details.update(header, stage=out.name, fallback_windows=n_u.count(0),
                   low_support_windows=sum(x <= 10 for x in n_u),
                   peak_rss_kib=peak(), scores=scores, inference=timing,
                   checks='passed', forecasts_frozen=True)
    if rehearsal:
        details['R1'] = r1(details)
    else:
        details['rehearsal_no_test'] = list(ties)
    save(out / 'summary.json', details)
    return details


def reopen_gate(out, rehearsal):
    saved = json.loads((out / 'rehearsal' / 'summary.json').read_bytes())
    require(saved == json.loads(json.dumps(rehearsal)) and saved['stage'] == 'rehearsal'
            and saved['checks'] == 'passed' and saved['forecasts_frozen']
            and saved['R1'] == r1(saved), 'missing or inconsistent R1')
    return saved['R1']


def study(stream, n, links, out, header, synthetic):
    start = clock()
    folds, hold, order, coverage = split(stream, n, links, out)
    header = dict(header, coverage=coverage, grouping_ns=clock() - start, synthetic=synthetic)
    require(synthetic or len(hold) >= 2000, 'insufficient confirmation coverage')
    print(out.name, 'training-only rehearsal', flush=True)
    first = stage(stream, folds[:3], folds[3], order, out / 'rehearsal', header, True)
    gate = reopen_gate(out, first)
    print('R1 saved before confirmation:', json.dumps(gate, sort_keys=True), flush=True)
    if gate['likely_inconclusive_at_margin']:
        print('A 0.001 gain would likely be inconclusive. No settings changed.', flush=True)
    # The only transition into confirmation. R1 never chooses a model or setting.
    print(out.name, 'locked comparison', flush=True)
    final = stage(stream, folds, hold, order, out / 'confirmation', header,
                  False, tuple(gate['no_test']))
    require(reopen_gate(out, first) == gate, 'R1 changed')
    return dict(elapsed_ns=clock() - start, peak_rss_kib=peak(),
                fit_and_test_originals=[sum(map(len, folds)), len(hold)],
                primary=final['scores']['primary'])


def checks(out):
    data.checks()
    roles.checks()
    scorer.checks()
    deploy.checks(out)
    folds = [list(range(j, 100, 4)) for j in range(4)]
    order = list(range(199, -1, -1))
    sub, ref, calls = plan(folds[:3], folds[3], order)
    require(len(ref) == 150 and all(len(b) == 100 for _, b in calls)
            and set(sub).isdisjoint(folds[3]), 'pseudo-confirmation in fit')
    for bad in (folds[:3] + [folds[2]], folds):
        try:
            plan(bad, folds[3], order)
        except ValueError:
            continue
        raise AssertionError('accepted overlapping fold')
    # A missing or partial R1 cannot unlock confirmation.
    try:
        reopen_gate(out, {})
    except FileNotFoundError:
        pass
    else:
        raise AssertionError('accepted missing R1')
    (out / 'rehearsal').mkdir()
    save(out / 'rehearsal' / 'summary.json', dict(stage='rehearsal', checks='failed'))
    try:
        reopen_gate(out, dict(stage='rehearsal', checks='failed'))
    except ValueError:
        pass
    else:
        raise AssertionError('accepted failed R1')
    test = dict(diagnostics=dict(changed_pairs=dict(ward=0, mean=1)),
                scores=dict(originals=10, den=120, unit=10**9, r=60000000, two_r=120000000))
    require(r1(test)['no_test'] == ['ward'] and r1(test)['likely_inconclusive_at_margin'],
            'R1 equality boundary')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['smoke', 'staged'], required=True)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--revision', default='development')
    parser.add_argument('--data', type=Path, default=Path('binary/animals/faces/train.x'))
    parser.add_argument('--source-links', type=Path, help='private JSON array of original index pairs')
    args = parser.parse_args()
    start = clock()
    os.umask(0o077)
    out = args.out
    require(out.resolve().is_relative_to(Path('runs').resolve()), 'output must be under runs')
    if args.mode == 'staged':
        revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
        require(args.revision == revision and len(revision) == 40, 'revision mismatch')
        require(not subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no']),
                'tracked changes')
        require(args.data.parts[-4:] == ('binary', 'animals', 'faces', 'train.x'),
                'only the existing private training cut is eligible')
    out.mkdir(parents=True)
    src = Path(__file__).resolve().parent
    lib = out / 'kernels.so'
    flags = ['-std=c++17', '-O3', '-march=native', '-DNDEBUG', '-fPIC', '-shared']
    subprocess.run(['g++', *flags, str(src / 'distill158_native.cpp'),
                    str(src / 'distill158_boot.cpp'), '-o', str(lib)], check=True)
    data.load(lib)
    scorer.load(lib)
    header = dict(revision=args.revision, seeds=SEEDS, python=platform.python_version(),
                  compiler=subprocess.check_output(['g++', '-dumpfullversion'], text=True).strip(),
                  flags=flags, cpu_threads=1, roles=16, teacher_k=31, bootstrap_draws=10000)
    check_dir = out / 'checks'
    check_dir.mkdir()
    checks(check_dir)
    print('Artificial arithmetic, data, fit, deployment and scoring checks passed.', flush=True)
    smoke = out / 'synthetic'
    smoke.mkdir()
    with BytesIO(random.Random(SEEDS['synthetic']).randbytes(SMOKE_N * PHOTO)) as fake:
        trial = study(fake, SMOKE_N, [], smoke, header, True)
    # Worst quadratic work (grouping and neighbor calls) scales by <12x.
    # Apply that multiplier to the entire smoke including fixed-cost clustering,
    # add 50 percent and a further minute. Stop before opening private files.
    estimate = 60 * 10**9 + 18 * trial['elapsed_ns']
    trial.update(estimated_private_ns=estimate, elapsed_including_build_ns=clock()-start,
                 compiler_peak_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    save(out / 'smoke.json', trial)
    print('Artificial throughput', json.dumps(trial), flush=True)
    require(max(peak(), trial['compiler_peak_kib']) < 2 * 1024**2 and
            clock() - start + estimate <= 1700 * 10**9, 'resource estimate exceeds limit')
    if args.mode == 'smoke':
        return

    private = out / 'private'
    private.mkdir()
    links = [] if args.source_links is None else json.loads(args.source_links.read_text())
    require(isinstance(links, list), 'invalid known source links')
    with args.data.open('rb') as stream:
        original = os.fstat(stream.fileno())
        require(original.st_size == N * PHOTO, 'missing or invalid training cut')
        result = study(stream, N, links, private, header, False)
        after = os.fstat(stream.fileno())
        require((after.st_size, after.st_mtime_ns) == (original.st_size, original.st_mtime_ns),
                'source changed')
    result.update(total_ns=clock()-start, compiler_peak_kib=trial['compiler_peak_kib'])
    save(out / 'complete.json', result)
    print('Finished', json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
