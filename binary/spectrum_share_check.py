"""Charge both teachers, packet delivery, calibration and planning on a batch."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import process_time_ns

import numpy as np

import spectrum
import spectrum_choice_worlds as sensor
import spectrum_demo as demo
import spectrum_share as learn
import spectrum_share_worlds as env
import world126


ARMS = ('pair', 'a', 'b', 'silent', 'direct', 'central')
FRESH = tuple(range(78534000, 78534005))
JOINT = tuple(range(78535000, 78535005))
COUNT = 12
BUDGET = 84
CPU_NS = 90_000_000_000


def _train(station, layout, name='source'):
    used = 0

    def read(x, b):
        nonlocal used
        used += 1
        return sensor.reply(layout, b, x)

    packet = station.train(read, name)
    if used != 8 or len(packet) != 113:
        raise RuntimeError('Unexpected acquisition cost')
    return packet


def teach(seed, root):
    """Machine B sees only its own source and a reset interface."""
    world126.tables()
    prior = env.source(seed, 'b')
    teacher = learn.Station()
    packet = _train(teacher, prior)
    with (root/'B.csb').open('xb') as f:
        f.write(teacher.dumps())
    with (root/'rule.csr').open('xb') as f:
        f.write(packet)


def _source_replay(station, name, actual, seed, role):
    world = station.book.world(name)
    start, actions = demo._challenge(seed, role)
    model = world.resolve()
    if (not np.array_equal(model.links, actual) or not np.array_equal(
            model.forecast(start, actions), demo._replay(actual, start, actions))):
        raise RuntimeError('Old skill changed')


def _restore(raw, factory=learn.Station):
    restored = factory.loads(raw)
    if restored.dumps() != raw:
        raise RuntimeError('Changed on restart')
    return restored


def _children_ns():
    data = resource.getrusage(resource.RUSAGE_CHILDREN)
    return round(1e9*(data.ru_stime+data.ru_utime))


def _pair_teacher(seed, root):
    start = _children_ns()
    subprocess.run([sys.executable, str(Path(__file__).resolve()), 'teach', str(root),
                    '--seed', str(seed)], check=True, stdout=subprocess.DEVNULL)
    return _children_ns()-start


def _replay(stations, tasks, reads, rows, owners):
    # After scoring, restart from evidence and verify all twelve paths,
    # including uncertain guesses. No actual outcome enters the model.
    for i, (target, before, row, owner) in enumerate(zip(tasks, reads, rows, owners, strict=True)):
        snapshot, counts = stations[owner].recall(i)
        if any(not np.array_equal(a, b) for a, b in (
                (snapshot.links, before.snapshot.links), (counts, before.counts),
                (snapshot.measured, before.snapshot.measured))):
            raise RuntimeError('Target memory changed on restart')
        path = snapshot.forecast(target.start, map(int, row['commands']))
        if sha256(path.tobytes()).hexdigest() != row['forecast']:
            raise RuntimeError('Restart changed the forecast')


def _without(raw, tasks, rows, received, factory=learn.Station):
    """Withdraw the original B packet. Prior direct evidence must survive."""
    station = _restore(raw, factory)
    before = station.book.dumps()
    previous = [station.recall(i)[1] for i in range(len(tasks))]
    station.withdraw()
    for i, (task, row) in enumerate(zip(tasks, rows, strict=True)):
        snapshot, counts = station.recall(i)
        unsupported = ((counts != 1)[None, :] & ~snapshot.measured[..., 1])
        row['unresolved_after_withdrawal'] = int(unsupported.sum())
        row['lost_support'] = int((unsupported & (previous[i] == 1)[None, :]).sum())
        path = snapshot.forecast(task.start, map(int, row['commands']))
        row['withdrawal_changes_forecast'] = sha256(path.tobytes()).hexdigest() != row['forecast']
    station.offer(received)
    if station.book.dumps() != before or station.dumps() != raw:
        raise RuntimeError('Withdrawal changed measurements')


def run(seed, arm, root, joint=False, *, receive_only=False, keep_ties=False):
    """The harness owns the hidden maps. Each Station gets only public inputs."""
    if keep_ties and (not joint or arm not in ('a', 'b')):
        raise ValueError('The extra comparison covers XOR solos only')
    if arm not in ARMS or (receive_only and arm != 'pair'):
        raise ValueError('Unknown treatment')
    world126.tables()
    if joint:
        import spectrum_xor
        import spectrum_xor_worlds
        factory = spectrum_xor.KeepTies if keep_ties else spectrum_xor.Station
        generator = spectrum_xor_worlds.targets
    else:
        factory, generator = learn.Station, env.targets
    tasks = list(generator(seed))
    if len(tasks) != COUNT:
        raise RuntimeError('Wrong batch size')
    prior_a = env.source(seed, 'a') if arm in ('pair', 'a', 'silent', 'central') else None
    prior_b = env.source(seed, 'b') if arm in ('b', 'silent', 'central') else None
    stations = [factory() for _ in range(2 if arm == 'silent' else 1)]
    first = stations[0]
    elapsed = _pair_teacher(seed, root) if arm == 'pair' and not receive_only else 0
    tick = process_time_ns()
    if prior_a is not None:
        _train(first, prior_a)
    if prior_b is not None:
        _train(stations[-1], prior_b, 'second' if arm == 'central' else 'source')
    tuition = 8*(int(prior_a is not None)+int(prior_b is not None)+int(arm == 'pair'))
    old = [s.dumps() for s in stations]
    packet = b''
    if arm == 'pair':
        packet = (root/'rule.csr').read_bytes()
        first.offer(packet)
    wire = len(packet)
    slots = (wire+71)//72
    spare = BUDGET-tuition-slots-5*COUNT
    # Every new layout gets 4 anchor boards and 1 check. A failed check
    # can draw up to 3 more. Solos spend saved tuition on real evidence.
    reserves = [spare] if arm != 'silent' else [spare//2, spare//2]
    owners = [i % len(stations) for i in range(COUNT)]
    answers, outputs = [], []
    elapsed += process_time_ns()-tick
    for i, (task, owner) in enumerate(zip(tasks, owners, strict=True)):
        tick = process_time_ns()
        station = stations[owner]
        result = station.calibrate(i, task.read, task.start, task.goal, reachable=True,
                                   allowance=5+min(3, reserves[owner]))
        reserves[owner] -= result.used-5
        if reserves[owner] < 0:
            raise RuntimeError('Reset budget overrun')
        answers.append(result)
        outputs.append(learn.plan(result.snapshot, task.start, task.goal))
        elapsed += process_time_ns()-tick

    tick = process_time_ns()
    raw = [s.dumps() for s in stations]
    if arm == 'pair':
        with (root/'A.csb').open('xb') as f:
            f.write(raw[0])
    elapsed += process_time_ns()-tick
    if elapsed > CPU_NS:
        raise RuntimeError('CPU ceiling exceeded, comparison invalid')
    resets = tuition+sum(r.used for r in answers)
    if resets+slots+sum(reserves) != BUDGET:
        raise RuntimeError('Total accounting mismatch')

    # Scoring starts only after each arm has committed its complete batch.
    rows = []
    for task, answer, (plan, forecast, unsupported, work) in zip(
            tasks, answers, outputs, strict=True):
        path = demo._replay(task.links, task.start, plan.commands)
        errors = int((path != forecast).sum())
        mapping = answer.snapshot
        if errors and not unsupported:
            raise RuntimeError('Wrong directly supported path')
        if ((mapping.links ^ task.links) & mapping.measured).any():
            raise RuntimeError('Wrong direct measurement')
        wrong = int((mapping.links != task.links).sum())
        accepted = answer.accepted
        rows.append(dict(kind=task.kind, resets=answer.used, reason=answer.reason,
                         accepted=accepted, false_transfer=accepted and wrong > 0,
                         wrong_signs=wrong, unsupported=unsupported,
                         commands=''.join(map(str, plan.commands)), predicted=plan.distance,
                         forecast=sha256(forecast.tobytes()).hexdigest(), wrong_cells=errors,
                         distance=int((path[-1] != task.goal).sum()), work=work,
                         probe=spectrum._pack(answer.probe).hex()))
    restored = [_restore(record, factory) for record in raw]
    _replay(restored, tasks, answers, rows, owners)
    if prior_a is not None:
        _source_replay(restored[0], 'source', prior_a, seed, 412)
    if prior_b is not None:
        _source_replay(restored[-1], 'second' if arm == 'central' else 'source',
                       prior_b, seed, 414)
    teacher_bytes = 0
    if arm == 'pair':
        _without(raw[0], tasks, rows, packet, factory)
        if not receive_only:
            # Only this independent audit may open B's private book.
            book = (root/'B.csb').read_bytes()
            teacher_bytes = len(book)
            b = _restore(book)
            _source_replay(b, 'source', env.source(seed, 'b'), seed, 414)
            if b.book.world('source').export_rule() != packet:
                raise RuntimeError('Mismatched packet')
    report = dict(arm=arm, seed=seed, tuition=tuition, wire=wire, resets=resets,
                  cost=resets+slots, before_bytes=sum(map(len, old))+teacher_bytes,
                  after_bytes=sum(map(len, raw))+teacher_bytes, rows=rows)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return report, dict(seed=seed, arm=arm, cpu_ns=elapsed, peak_kib=peak)


def summary(record):
    rows = record['rows']
    return dict(hits=sum(r['distance'] == 0 for r in rows),
                exact_paths=sum(r['distance'] == 0 and r['wrong_cells'] == 0 for r in rows),
                strict_hits=sum(r['distance'] == 0 and r['accepted'] for r in rows),
                wrong_paths=sum(r['wrong_cells'] > 0 for r in rows),
                false_hits=sum(r['predicted'] == 0 and r['distance'] > 0 for r in rows),
                false_transfers=sum(r['false_transfer'] for r in rows),
                abstentions=sum(not r['accepted'] for r in rows),
                fully_measured=sum(r['resets'] == 8 for r in rows),
                resets=record['resets'], cost=record['cost'],
                ranking=sum(r['work']['packed']+r['work']['projected'] for r in rows))


def _trial(job):
    seed, arm, joint = job
    with TemporaryDirectory() as folder:
        result = run(seed, arm, Path(folder), joint)
    print(*job, summary(result[0]), flush=True)
    return result


def write(path, data):
    with path.open('x') as out:
        json.dump(data, out, sort_keys=True, separators=(',', ':'))
        out.write('\n')


def score(root, seeds, workers, joint=False):
    jobs = [(s, a, joint) for j, s in enumerate(seeds) for a in ARMS[j:]+ARMS[:j]]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        values = list(pool.map(_trial, jobs))
    records = {(r['seed'], r['arm']): r for r, _ in values}
    for s in seeds:
        write(root/f'batch-{s}.json', {a: records[s, a] for a in ARMS})
    write(root/'timing.json', [t for _, t in values])
    write(root/'scores.json', {a: [summary(records[s, a]) for s in seeds] for a in ARMS})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('teach', 'receive', 'score', 'pilot'))
    cli.add_argument('directory', type=Path)
    cli.add_argument('--seed', type=int, default=120971)
    cli.add_argument('--workers', type=int, default=3, choices=(1, 2, 3, 4))
    cli.add_argument('--xor', action='store_true', help='Use independently shifted XOR factors')
    args = cli.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    if args.action == 'teach':
        teach(args.seed, args.directory)
    elif args.action == 'receive':
        data, _ = run(args.seed, 'pair', args.directory, args.xor, receive_only=True)
        write(args.directory/'received.json', data)
        print(summary(data))
    else:
        seeds = JOINT if args.xor else FRESH
        score(args.directory, seeds if args.action == 'score' else (args.seed,), args.workers, args.xor)
