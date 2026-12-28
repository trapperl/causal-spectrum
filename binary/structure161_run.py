"""161. One sealed comparison of information, fresh counts and count reuse.

Smoke mode uses invented inputs only. Staged mode repeats that entire gate
before reading the private membership file. There is no resume or tuning.
"""

import argparse
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
from time import perf_counter_ns as clock

import distill158_data as data
from distill158_deploy import require
from distill158_run import peak, save
import distill159_inputs as inputs
import structure161_brier as brier
import structure161_checks as checks
import structure161_folds as folds
import structure161_permute as permute
import structure161_q as q

SOURCE = Path(__file__).resolve().parent
SECOND = 10**9
MIB = 1024**2
SEEDS = dict(split=15801, saved_order=15802, artificial=16005, sides=[16112, 16113],
             shuffles=dict(D=16120, C=16121, H=16122, N0=16123))
SETTINGS = dict(fold_sizes=list(folds.SIZES), map_folds=[0, 1], evaluation=[2, 3],
                readout_originals=2572, roles=16, kept_signs=4, contexts=70,
                joint_pseudocount=1, target=[1, 1000], Q_multiplier=[5, 2],
                brier_multiplier=[11, 4], draws_per_rival=7999, maximum_exceedances=49)


def prepare(out, revision):
    require(sys.version_info[:2] == (3, 12), 'Python 3.12 required')
    flags = ['-std=c++17', '-O3', '-march=native', '-DNDEBUG', '-fPIC', '-shared']
    kernel = out/'kernels.so'
    subprocess.run(['g++', *flags, str(SOURCE/'distill158_native.cpp'),
                    str(SOURCE/'structure161_permute.cpp'), '-o', str(kernel)], check=True)
    data.load(kernel)
    permute.load(kernel)
    require(set(folds.ARMS) == set(permute.RIVALS) == set(q.MAPS) == set(brier.ARMS)
            and list(permute.RIVALS) == ['D', 'C', 'H', 'N0'] and permute.DRAWS == 7999,
            'configuration mismatch')
    checks.checks(out)
    permute.checks()
    q.checks()
    brier.checks()
    print('Artificial unit checks passed.', flush=True)
    return dict(revision=revision, settings=SETTINGS, seeds=SEEDS, flags=flags,
                python=platform.python_version(), cpu_threads=1,
                compiler=subprocess.check_output(['g++', '-dumpfullversion'], text=True).strip())


def run_panel(stream, manifest, root, header, *, invented=None):
    """No original, table, forecast or individual deletion leaves this stage."""
    require(manifest.synthetic == (invented is not None), 'panel type mismatch')
    root.mkdir()
    start = clock()
    frozen = folds.freeze(stream, manifest, root)
    blinded, predictions, identical, audit, timing = frozen
    isolation_ns = 0
    if manifest.synthetic:
        t = clock()
        checks.isolation(invented, manifest, root, frozen)
        isolation_ns = clock()-t
    require(audit['sealed'], 'missing forecast barrier')
    print(root.name, 'sealed maps, routes and all predictions', flush=True)
    t = clock()
    labels = inputs.truth(stream, manifest, 2) + inputs.truth(stream, manifest, 3)
    split = folds.COUNT
    routes, bits = blinded['routes'], blinded['picks']
    require(len(labels) == 2*len(bits) == 4*split, 'score coverage')
    timing['score_input'] = clock()-t
    # No forecasts passed here. Q and the independently accumulated C++
    # shuffle observations must agree for every available contrast.
    t = clock()
    ranks = permute.test(routes, labels, bits, split)
    timing['permutations'] = clock()-t
    streams = {}
    for key, record in ranks.items():
        rival = key.split('_')[1]
        require(record['seed'] == SEEDS['shuffles'][rival] and
                streams.setdefault(rival, record['stream_ns']) == record['stream_ns'],
                'wrong permutation stream')
    require(len(ranks) == 8 and len(streams) == 4, 'missing permutation')
    timing['by_rival'] = streams
    budget = audit['budget_ok']
    info = q.assess(routes, labels, bits, split, ranks, budget, identical)
    timing.update(info['elapsed_ns'])
    # This path may read fitted answers, but cannot revise the map decision.
    t = clock()
    loss = brier.assess(predictions, labels, split, info['pooled'], budget,
                        identical=('C', 'D') in identical)
    timing['brier'] = clock()-t
    headline = dict(primary=info['primary'], C_H=info['contrasts']['C_H']['verdict'],
                    H_C=info['contrasts']['C_H']['reverse_verdict'],
                    fresh=loss['fresh_verdict'], reuse=loss['contrasts']['R']['verdict'],
                    interaction=loss['contrasts']['J']['verdict'])
    width = max(audit['operator']['max_integer_bits'], info['max_integer_bits'],
                loss['max_integer_bits'], *(r['max_bits'] for r in ranks.values()))
    timing['isolation_checks'] = isolation_ns
    timing['panel_excluding_isolation'] = clock()-start-isolation_ns
    report = dict(header, synthetic=manifest.synthetic, originals=len(bits), headline=headline,
                  audit=audit, information=info, permutations=ranks, brier=loss,
                  elapsed_ns=timing, max_integer_bits=width, peak_rss_kib=peak())
    print(root.name, json.dumps(headline), flush=True)
    return report


def disk(directory):
    return sum(p.stat().st_size for p in directory.rglob('*') if p.is_file())


def size_check(out, report):
    # Allow a generous multiple of one full-size panel, plus 50% time
    # headroom and setup. The per-rival times are already in permutations.
    panel = report['elapsed_ns']['panel_excluding_isolation']
    setup = 30*SECOND
    return dict(panel_ns=panel, setup_ns=setup, projected_private_ns=(3*(panel+setup)+1)//2,
                peak_rss_kib=peak(), compiler_peak_kib=resource.getrusage(
                    resource.RUSAGE_CHILDREN).ru_maxrss,
                projected_disk_bytes=disk(out)+2*disk(out/'synthetic')+2*MIB,
                projected_aggregate_bytes=3*len(json.dumps(report).encode())+65536)


def gate(control, start):
    estimate = control['estimate']
    require(control['synthetic'] and control['replay160']['verified'] and
            control['originals'] == 5144, 'invalid negative control')
    require(control['headline']['primary'] == control['information']['primary']
            and control['headline']['primary'] in ('miss', 'inconclusive', 'unavailable'),
            'random data passed the structural gate, stop for review')
    require(max(estimate['compiler_peak_kib'], 2*peak()) < 2*1024**2 and
            estimate['projected_disk_bytes'] < 200*MIB and
            estimate['projected_aggregate_bytes'] < 950000 and
            clock()-start+estimate['projected_private_ns'] < 1700*SECOND,
            'artificial resource gate failed')


def smoke(out, header, start):
    t = clock()
    manifest, raw = checks.source()
    source_ns = clock()-t
    with BytesIO(raw) as stream:
        t = clock()
        replay = checks.replay(stream, manifest)
        replay_ns = clock()-t
        print('Verified 160 artificial replay', json.dumps(replay), flush=True)
        control = run_panel(stream, manifest, out/'synthetic', header, invented=raw)
    control.update(replay160=replay, artificial_input_ns=source_ns, replay_ns=replay_ns,
                   estimate=size_check(out, control), elapsed_to_gate_ns=clock()-start)
    path = out/'control.json'
    save(path, control)
    loaded = json.loads(path.read_bytes())
    require(loaded == json.loads(json.dumps(control)), 'control changed')
    print('Resource estimate', json.dumps(loaded['estimate']), flush=True)
    gate(loaded, start)
    return loaded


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
        rev = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
        require(len(rev) == 40 and args.revision == rev, 'revision mismatch')
        require(not subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no']),
                'tracked changes')
        require(args.data.parts[-4:] == ('binary', 'animals', 'faces', 'train.x')
                and args.manifest.name == 'membership.private.json', 'expected 158 inputs')
    out.mkdir(parents=True)
    header = prepare(out, args.revision)
    control = smoke(out, header, start)
    if args.mode == 'smoke':
        return
    # Sole private entry point. No full-file digest or closed data reads.
    manifest = inputs.load_manifest(args.manifest)
    require(not manifest.synthetic, 'private membership required')
    with args.data.open('rb', buffering=0) as stream:
        before = identity(stream)
        require(before[2] == 13730*4096, 'wrong training cut size')
        report = run_panel(stream, manifest, out/'private', header)
        require(identity(stream) == before, 'training cut changed during study')
    require(control == json.loads((out/'control.json').read_bytes()), 'control changed')
    report.update(control_verified=True, elapsed_total_ns=clock()-start, peak_rss_kib=peak())
    save(out/'summary.json', report)
    size = disk(out)
    require(size < 200*MIB-65536 and clock()-start < 1740*SECOND and peak() < 2*1024**2
            and sum((out/p).stat().st_size for p in ('control.json', 'summary.json')) < 950000,
            'resource limit')
    save(out/'complete.json', dict(revision=args.revision, total_ns=clock()-start,
                                  disk_bytes_before_marker=size, headline=report['headline']))
    print('Completed 161', flush=True)


if __name__ == '__main__':
    main()
