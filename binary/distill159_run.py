"""159. Synthetic checks, exact rehearsal replay, then three isolated rotations.

Only the staged mode can read the saved 158 fit folds. There is no entry point
for skipping the replay, changing a score fold or resuming after a failure.
"""

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import platform
from random import Random
import resource
import subprocess
from time import perf_counter_ns as clock

import distill158_data as data
import distill158_roles as old_roles
import distill158_score as old_score
from distill158_deploy import require
from distill158_run import peak, save

import distill159_deploy as deploy
import distill159_inputs as inputs
import distill159_roles as roles
import distill159_score as score

SOURCE = Path(__file__).resolve().parent
SMOKE_N = 4096
SEEDS = dict(split=15801, order=15802, shuffle=15803, artificial=15905,
             bootstrap_by_fold=[15910, 15911, 15912, 15913])
MAIN = (0, 1, 2)
CONTROL = ('mean', 'ward')


def reference(arm, changes):
    return dict(pair_totals=arm['pair_totals'], total=arm['total'],
                joint_total=arm['joint_total'], changed_pairs={k: changes[k] for k in CONTROL})


def published():
    """Read only 158's public rehearsal aggregates. Never use its confirmation."""
    path = SOURCE.parent / 'results/158-distillation/rehearsal.json'
    old = json.loads(path.read_bytes())
    require(old['revision'] == '177e5903ae10667e62c2d8da19b1dfcee78e26fc'
            and old['stage'] == 'rehearsal' and old['synthetic'] is False
            and old['checks'] == 'passed' and old['scores']['originals'] == 2572,
            'wrong 158 replay reference')
    ref = reference(old['scores']['arms']['fixed'], old['diagnostics']['changed_pairs'])
    require(len(ref['pair_totals']) == 6 and sum(ref['pair_totals']) == ref['total']
            == 21901526800797 and ref['joint_total'] == 4666733389605
            and ref['changed_pairs'] == dict(mean=1151, ward=1625), 'wrong rehearsal totals')
    return ref


def artificial_reference(stream, manifest):
    """For the artificial gate only, compute targets with the original 158 fit and loss."""
    require(manifest.synthetic, 'artificial reference only')
    addr, soft, actual, _ = inputs.training(stream, manifest, 3)
    models, audit = old_roles.fit(addr, soft, actual)
    route, rows = models['fixed']
    _, test = inputs.evaluation(stream, manifest, 3)
    answers = [rows[route[u]] for u in test]
    truth = inputs.truth(stream, manifest, 3)
    per_source = [[0] * old_score.WIDTH for _ in manifest.folds[3]]
    arm, _ = old_score._arm(answers, truth, old_score.ARMS.index('fixed'), per_source, None)
    return reference(arm, audit['changed_pairs'])


def validate_replay(saved, expected):
    require(saved['fold'] == 3 and saved['forecasts_frozen'], 'bad replay stage')
    result = saved['scores']
    actual = reference(result['arms']['protect'], saved['diagnostics']['changed_pairs'])
    for key in expected:
        require(expected[key] == actual[key], '158 replay mismatch in ' + key)
    if not saved['synthetic']:
        require(result['originals'] == 2572 and saved['training_originals'] == 7718
                and saved['diagnostics']['min_support'] == 14
                and saved['diagnostics']['min_witness_support'] == 14,
                '158 replay support or coverage mismatch')
    penalties = {k: result['vs_controls'][k]['primary_penalty'] for k in CONTROL}
    warning = any(v >= result['margin'] for v in penalties.values())
    require(warning == result['likely_inconclusive_at_margin'], 'replay precision warning')
    return dict(exact_match=True, observed=actual, primary_penalties=penalties,
                denominator=result['den'] * result['unit'], margin=result['margin'],
                likely_inconclusive_at_margin=warning)


def freeze(stream, manifest, fold, directory):
    """Return only an aggregate audit and a seal. No model is reused in another fit."""
    directory.mkdir()
    t = clock()
    addr, soft, actual, stats = inputs.training(stream, manifest, fold)
    bank_ns = clock() - t
    t = clock()
    models, audit = roles.fit(addr, soft, actual)
    fit_ns = clock() - t
    private = audit.pop('_private')
    counts = Counter(addr)
    require(list(private['support']) == [counts[u] for u in range(256)], 'fit support')
    require(set(models) == set(deploy.ARMS) and all(
        audit['budget_ok'][k] == (len(models[k][1]) == 17) for k in deploy.MATCHED),
        'budget audit')
    save(directory / 'fit.private.json', dict(soft=soft, traces=private))
    del addr, soft, actual, private
    t = clock()
    masked, addresses = inputs.evaluation(stream, manifest, fold)
    forecasts, storage, timing = deploy.predict(directory, models, masked, addresses)
    require(len(addresses) == 2 * len(manifest.folds[fold]), 'evaluation size')
    inference_ns = clock() - t
    # Save every model's scores-to-be as immutable integer predictions. Only
    # after all required rotations reach this line may their labels be scored.
    path = directory / 'forecasts.private.json'
    save(path, dict(fold=fold, predictions=forecasts, support=[counts[u] for u in addresses]))
    digest = sha256(path.read_bytes()).digest()
    details = dict(fold=fold, synthetic=manifest.synthetic, training_originals=sum(counts.values())//2,
                   forecasts_frozen=True, teacher=stats, diagnostics=audit, storage=storage,
                   inference=timing, elapsed_ns=dict(prepare_and_teacher=bank_ns,
                   fit=fit_ns, deployment_and_evaluation=inference_ns))
    return directory, digest, details


def evaluate(stream, manifest, frozen):
    directory, digest, details = frozen
    packet = (directory / 'forecasts.private.json').read_bytes()
    require(sha256(packet).digest() == digest, 'sealed forecasts changed')
    forecast = json.loads(packet)
    fold = details['fold']
    require(forecast['fold'] == fold, 'forecast fold mismatch')
    audit = details['diagnostics']
    t = clock()
    held = inputs.truth(stream, manifest, fold)
    results = score.score(forecast['predictions'], held, fold=fold,
                          partition_changes=audit['changed_pairs'],
                          budget_ok=audit['budget_ok'], support=forecast['support'])
    require(results['originals'] == len(manifest.folds[fold]), 'score coverage')
    details['elapsed_ns']['evaluation_and_bootstrap'] = clock() - t
    details['scores'] = results
    details['peak_rss_kib'] = peak()
    return details


def study(stream, manifest, out, header, expected):
    start = clock()
    out.mkdir()
    print(out.name, 'replay on fold 3', flush=True)
    replay = evaluate(stream, manifest, freeze(stream, manifest, 3, out / 'fold3'))
    replay.update(header)
    replay['gate'] = validate_replay(replay, expected)
    path = out / 'replay.json'
    save(path, replay)
    saved = json.loads(path.read_bytes())
    require(saved == json.loads(json.dumps(replay)) and
            saved['gate'] == validate_replay(saved, expected), 'replay record changed')
    print('Replay saved and rechecked', json.dumps(saved['gate']), flush=True)
    if saved['gate']['likely_inconclusive_at_margin']:
        print('A 0.001 gain may not clear zero. Proceeding without tuning.', flush=True)

    # One barrier for the three main fits. No scoring function in this loop.
    frozen = []
    for f in MAIN:
        print(out.name, 'freezing predictions for fold', f, flush=True)
        frozen.append(freeze(stream, manifest, f, out / ('fold' + str(f))))
    require(tuple(item[2]['fold'] for item in frozen) == MAIN, 'missing rotation')
    print(out.name, 'all three forecast files frozen, scoring', flush=True)
    rotations = [evaluate(stream, manifest, state) for state in frozen]
    pooled = score.aggregate([r['scores'] for r in rotations])
    require(pooled['originals'] == sum(len(manifest.folds[f]) for f in MAIN)
            and (manifest.synthetic or pooled['originals'] == 7718), 'pooled coverage')
    require(saved == json.loads(path.read_bytes()), 'replay modified')
    report = dict(header, synthetic=manifest.synthetic, rotations=rotations, pooled=pooled,
                  elapsed_ns=clock()-start, peak_rss_kib=peak(), replay_verified=True)
    save(out / 'summary.json', report)
    return dict(study_ns=report['elapsed_ns'], peak_rss_kib=peak(),
                originals=pooled['originals'], primary=pooled['primary'], broader=pooled['broader'])


def gate_checks(expected):
    """Every replay invariant is a stop condition, even by one integer unit."""
    reference_arm = {k: expected[k] for k in ('total', 'pair_totals', 'joint_total')}
    sample = dict(fold=3, synthetic=False, training_originals=7718, forecasts_frozen=True,
                  diagnostics=dict(changed_pairs=expected['changed_pairs'],
                                   min_support=14, min_witness_support=14),
                  scores=dict(originals=2572, arms=dict(protect=reference_arm),
                              den=12*2572, unit=10**9, margin=12*2572*10**6,
                              vs_controls={k: dict(primary_penalty=12*2572*10**6)
                                           for k in CONTROL},
                              likely_inconclusive_at_margin=True))
    require(validate_replay(sample, expected)['likely_inconclusive_at_margin'],
            'replay power boundary')
    for key in ('total', 'joint_total', *range(6), *CONTROL):
        bad = json.loads(json.dumps(sample))
        arm = bad['scores']['arms']['protect']
        if key in CONTROL:
            bad['diagnostics']['changed_pairs'][key] += 1
        elif type(key) is int:
            arm['pair_totals'][key] += 1
        else:
            arm[key] += 1
        try:
            validate_replay(bad, expected)
        except ValueError:
            continue
        raise AssertionError('gate accepted a corrupted replay metric')


def prepare(out, revision):
    flags = ['-std=c++17', '-O3', '-march=native', '-DNDEBUG', '-fPIC', '-shared']
    kernel = out / 'kernels.so'
    subprocess.run(['g++', *flags, str(SOURCE / 'distill158_native.cpp'),
                    str(SOURCE / 'distill159_boot.cpp'), '-o', str(kernel)], check=True)
    data.load(kernel)
    score.load(kernel)
    checks = out / 'checks'
    checks.mkdir()
    data.checks()
    inputs.checks()
    old_roles.checks()
    roles.checks()
    deploy.checks(checks / 'deployment')
    score.checks()
    gate_checks(published())
    print('Artificial checks passed, including failure cases.', flush=True)
    return dict(revision=revision, seeds=SEEDS, cpu_threads=1,
                flags=flags, python=platform.python_version(),
                compiler=subprocess.check_output(['g++', '-dumpfullversion'], text=True).strip(),
                settings=dict(roles=16, teacher_k=31, smoothing_per_joint_bin=1,
                              loss_units=10**9, bootstrap=42000, primary_rank=41650,
                              broader_rank=41900, required_gain_units=10**6))


def smoke(out, header, start):
    # Exercise the entire order of operations. The reference uses 158's actual
    # implementation on artificial bytes, never a saved private forecast.
    fake = inputs.synthetic_manifest(SMOKE_N)
    with BytesIO(Random(SEEDS['artificial']).randbytes(SMOKE_N * 4096)) as stream:
        target = artificial_reference(stream, fake)
        results = study(stream, fake, out / 'synthetic', header, target)
    # 10,290 / 3,072 fit representatives. Even quadratic neighbor searches
    # scale by <12x. Charge all four rotations at 18x plus one minute.
    estimate = 60 * 10**9 + 18 * results['study_ns']
    results.update(synthetic=True, estimated_private_ns=estimate, elapsed_ns=clock()-start,
                   compiler_peak_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    save(out / 'smoke.json', results)
    print('Artificial throughput', json.dumps(results), flush=True)
    require(max(peak(), results['compiler_peak_kib']) < 2 * 1024**2 and
            clock() - start + estimate <= 1700 * 10**9, 'resource estimate exceeds limit')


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
    require(out.resolve().is_relative_to(Path('runs').resolve()), 'output must be under runs')
    if args.mode == 'staged':
        sha = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
        require(len(sha) == 40 and args.revision == sha, 'revision mismatch')
        require(not subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no']),
                'tracked changes')
        require(args.data.parts[-4:] == ('binary', 'animals', 'faces', 'train.x')
                and args.manifest.name == 'membership.private.json', 'expected 158 inputs')
    out.mkdir(parents=True)
    header = prepare(out, args.revision)
    smoke(out, header, start)
    if args.mode == 'smoke':
        return
    # The only private entry point. No directory scans, no full-file hash,
    # and no byte access to the old confirmation, development or final sets.
    manifest = inputs.load_manifest(args.manifest)
    require(not manifest.synthetic, 'private manifest required')
    with args.data.open('rb', buffering=0) as stream:
        before = identity(stream)
        require(before[2] == 13730 * 4096, 'wrong training cut size')
        result = study(stream, manifest, out / 'private', header, published())
        require(identity(stream) == before, 'training cut changed during study')
    result.update(total_ns=clock()-start, compiler_peak_kib=resource.getrusage(
        resource.RUSAGE_CHILDREN).ru_maxrss)
    save(out / 'complete.json', result)
    print('Completed 159', json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
