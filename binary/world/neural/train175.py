"""175. A matched large JEPA pair with source-disjoint structure learning."""
import argparse
import copy
from dataclasses import dataclass
from functools import partial
from pathlib import Path
import sys
import time

import numpy as np
import torch

if __package__:
    from . import budget175, compare, continue174, data175, growing, guard, learner, memory
    from . import net175, schedule175 as plan, stream175, train
else:
    import budget175, compare, continue174, data175, growing, guard, learner, memory
    import net175, schedule175 as plan, stream175, train


check = guard.check
FORMAT = 'CSNEURAL175-1'
TARGET = 7*3600 + 30*60
TRACK = ('compound_reads_174', 'child_of_174_reads', 'correction_reads')
NAMES = ('reference', 'enhanced')
sources = plan.sources


def arm(index, library, device, tiny=False):
    check(index in (0, 1))
    factory = partial(net175.JEPA, tiny=tiny)
    a = (growing.GrowingArm(library, device, factory=factory) if index else
         learner.Arm(False, library, device, factory=factory))
    a.paired = True
    return a


def empty_progress():
    return dict(decode_s=0., wait_s=0., training_s=0., windows=0, times=[])


def fresh(pin, tape, batch, tiny):
    return dict(format=FORMAT, pin=pin, digest=tape.digest, train_count=tape.train_count,
                tiny=tiny, seed=learner.SEED, sampling_seed=plan.SEED,
                versions=train.fresh(pin)['versions'], batch=batch, epoch=0, group=0,
                captions_seen=0, curve=[], base=[0., 0.], read_base=dict.fromkeys(TRACK, 0),
                new_keys=[], progress=empty_progress(), epoch_start=0, projected_s=0)


def load(stream, *, expected_format=FORMAT):
    state = torch.load(stream, map_location='cpu', weights_only=True)
    check(state['format'] == expected_format and state['seed'] == learner.SEED and
          state['sampling_seed'] == plan.SEED and len(state['arms']) == 2 and
          state['batch'] in (8, 16, 32) and type(state['tiny']) is bool and
          len(state['curve']) == state['epoch'] and 0 <= state['group'] <= plan.GROUPS)
    return state


def restore(obj, exe, device, *, verify=False, recipe=None):
    """Consume CPU backing stores one arm at a time to bound verification RSS."""
    recipe = recipe or STANDARD
    check(obj['format'] == recipe.format)
    epoch, group = obj['epoch'], obj['group']
    expected = plan.steps(epoch, group, obj['batch'])
    stage = recipe.stage(epoch)
    stage.restore(obj.pop('stage'), group)
    arms = []
    states = obj.pop('arms')
    for i in range(2):
        a = recipe.arm(i, exe, device, obj['tiny'])
        state = states[i]
        a.load_state_dict(state)
        check(a.paired and a.step == expected and a.stats() == state['stats'])
        if i == 1:
            check(set(obj['new_keys']) <= set(a.centers))
            check(a.graph.end == (plan.N if epoch else plan.WARM))
            for scope in a.graph.scopes:
                check(getattr(scope.graph, 'epoch', None) == (epoch-1 if epoch else None))
        if verify:
            for model in (a.model, a.anchor):
                if model is not None:
                    check(all(torch.isfinite(t).all().item() for t in model.state_dict().values()))
            params = a.optimizer.param_groups[0]['params']
            check(len(params) == len({id(p) for p in params}) ==
                  sum(p.requires_grad for p in a.model.parameters()))
            for p, moments in a.optimizer.state.items():
                check(moments['exp_avg'].shape == moments['exp_avg_sq'].shape == p.shape)
                check(all(torch.isfinite(t).all().item() for t in moments.values() if torch.is_tensor(t)))
            del params, model
        else:
            arms.append(a)
        states[i] = None
        del a, state
    return arms, stage


def checkpoint(g, obj, arms, stage, exe, status, reason, peak=0, *, recipe=None):
    """Publish only after verifying the pair, graph and next example cursor."""
    guard.stage('save')
    recipe = recipe or STANDARD
    check(obj['format'] == recipe.format)
    epoch, group = obj['epoch'], obj['group']
    check(stage.bank.cursor == group*plan.B and stage.bank.epoch == epoch)
    check(arms[0].step == arms[1].step == plan.steps(epoch, group, obj['batch']))

    def write(f):
        # Do not retain the CPU copy of both optimizers during readback.
        torch.save(dict(obj, arms=[a.state_dict() for a in arms], stage=stage.state_dict()), f)
        cursor['costs']['snapshot_bytes'] = f.tell()

    def verify(f):
        guard.stage('verify')
        saved = load(f, expected_format=recipe.format)
        check(all(saved[k] == obj[k] for k in obj))
        restore(saved, exe, 'cpu', verify=True, recipe=recipe)
        return True

    cursor = {k: obj[k] for k in ('epoch', 'group', 'batch', 'train_count', 'curve',
                                  'captions_seen', 'versions', 'projected_s', 'progress')}
    cursor.update(reason=reason, updates=[a.step for a in arms], elapsed_s=g.elapsed,
                  costs=budget175.measure(arms, disk=g.disk, peak_allocated=peak,
                                          peak_reserved=g.peaks['gpu_bytes']))
    path = g.save(write, verify, cursor, status=status)
    print(status, reason, 'rounds', epoch, 'groups', group, 'steps_each', arms[0].step,
          'checkpoint_bytes', path.stat().st_size, 'elapsed_s', g.elapsed, flush=True)
    return path


def update_group(arms, stage, records, first, epoch, batch, resources, warm=False):
    """Keep the exact same augmented views for both arms and all four delays."""
    pending = {h: [] for h in data175.HORIZONS}
    seen = 0
    for h, j, window in plan.batches(records, first, epoch, warm, batch):
        inputs = stream175.augment(window, -1 if warm else epoch, first, h, j,
                                   allow_flip=not arms[0].model.disable_av_text)
        seen += int(inputs[2].any(1).sum())
        arms[0].update(inputs, first, h, collect=False)
        resources()
        result = arms[1].update(inputs, first, h, collect=not warm)
        resources()
        if not warm:
            pending[h].append(result)
            idx = data175.HORIZONS.index(h)
            size = batch//plan.B
            values = arms[1].last_error.numpy().reshape(plan.B, size, 3, growing.D)
            check(np.isfinite(values).all())
            stage.errors[first:first+plan.B, idx, j:j+size] = values
            arms[1].last_error = None
    if not warm:
        stage.bank.observe({h: learner.evidence_batch(v) for h, v in pending.items()}, first)
    return seen


@torch.no_grad()
def calibrate(enhanced, samples):
    check(enhanced.step == plan.CALIBRATION and enhanced.anchor is None)
    enhanced.anchor = copy.deepcopy(enhanced.model.target).eval().requires_grad_(False)
    points = [learner.array(enhanced.anchor.packets(*enhanced.tensors(items))) for items in samples]
    enhanced.probes = memory.Probes(np.concatenate(points), allow_no_text=True)
    enhanced.graph = memory.Memory(enhanced.library)


def warmup(arms, obj, tape, resources):
    ids = plan.calibration(tape)
    groups = [ids[i:i+8] for i in range(0, len(ids), 8)]
    samples = []
    with stream175.prefetch(tape, groups) as batches:
        for i, (records, _, _) in enumerate(batches):
            obj['captions_seen'] += update_group(arms, None, records, i*8, 0, 8, resources, True)
            samples.append((data175._rgb(np.stack([r[0][15] for r in records])),
                            data175._pcm(np.stack([r[1][15] for r in records])),
                            np.stack([r[2] for r in records])))
    calibrate(arms[1], samples)
    obj['base'] = [a.losses['base'] for a in arms]
    resources()


def evaluate(arms, tape, resources):
    # Use a fixed development panel and never draw growth evidence from it.
    start = tape.train_count
    stop = min(len(tape), start+400)
    tallies = [{}, {}]
    for first in range(start, stop, 4):
        parts = [data175.windows(tape.read(j), np.array([0, 24]), np.array([8, 8]))
                 for j in range(first, min(stop, first+4))]
        batch = tuple(np.concatenate(v) for v in zip(*parts))
        for a, tally in zip(arms, tallies):
            compare.accumulate(tally, batch, a.predict)
            resources()
    result = {name: compare.summary(t) for name, t in zip(NAMES, tallies)}
    check(all(row['records'] == stop-start for row in result.values()))
    return result


def publish(arms, obj, stage, resources):
    a = arms[1]
    previous = set(a.centers)
    used = [a.model.corrections[k] for k in obj['new_keys']
            if a.model.corrections[k] in a.optimizer.state]
    changed = int(torch.stack(used).detach().ne(0).any(1).sum().item()) if used else 0
    out = a.publish(stage.bank, stage.errors, resources)
    out.update(previous_new_vectors=len(obj['new_keys']), received_gradient=len(used),
               became_nonzero=changed)
    obj['new_keys'] = sorted(set(a.centers)-previous)
    for key, field in zip(TRACK, ('compound_reads', 'reads_with_learned_parent', 'correction_reads')):
        out[field] = a.reads[key] - obj['read_base'][key]
        obj['read_base'][key] = a.reads[key]
    return out


@dataclass(frozen=True)
class Recipe:
    """A paired job shares the cursor, verification and resource protocol."""
    format: str
    arm: object
    stage: object
    evaluate: object
    trainable: int
    rounds: int
    begin_round: object = None


STANDARD = Recipe(FORMAT, arm, continue174.Stage, evaluate, net175.TRAINABLE, 96)


def finish(arms, obj, stage, tape, g, resources, *, recipe=STANDARD):
    guard.stage('publish')
    growth = publish(arms, obj, stage, resources)
    guard.stage('score')
    row = recipe.evaluate(arms, tape, resources)
    n = plan.steps(1, 0, obj['batch']) - plan.CALIBRATION
    for i, name in enumerate(NAMES):
        value = arms[i].losses['base']
        row[name]['training_objective_base'] = (value-obj['base'][i])/n
        obj['base'][i] = value
    p = obj['progress']
    row.update(round=obj['epoch']+1, steps_each=arms[0].step, growth=growth,
               elapsed_s=g.elapsed, round_s=g.elapsed-obj['epoch_start'],
               decoded_windows_per_s=p['windows']/max(1.e-6, p['decode_s']),
               decoder_s=p['decode_s'], decoder_wait_s=p['wait_s'],
               paired_steps_per_s=n/max(1.e-6, p['training_s']))
    obj['curve'].append(row)
    obj.update(epoch=obj['epoch']+1, group=0, epoch_start=g.elapsed, progress=empty_progress())
    return recipe.stage(obj['epoch'])


def run(args, tape, g, *, recipe=STANDARD):
    guard.stage('sizing')
    gpu = args.device == 'cuda'
    torch.set_num_threads(1)
    if gpu:
        props = torch.cuda.get_device_properties(0)
        check(props.total_memory >= guard.GPU175)
        torch.cuda.set_per_process_memory_fraction(guard.ALLOC175/props.total_memory, 0)
        check(torch.cuda.is_bf16_supported())
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    def resources():
        if gpu:
            g.check(torch.cuda.max_memory_reserved())
        else:
            g.check()

    if args.continuation:
        check(recipe is STANDARD)
        guard.stage('restore')
        obj = g.load(load)
        expected = fresh(args.pin, tape, args.batch, False)
        check(all(obj[k] == expected[k] for k in ('pin', 'versions', 'tiny', 'batch',
                                                   'digest', 'train_count')))
        check((obj['epoch'], obj['group']) == (g.cursor['epoch'], g.cursor['group']))
        arms, stage = restore(obj, args.noise, args.device)
        budget175.preflight(arms, args.existing_bytes, disk=g.disk)
    else:
        arms = [recipe.arm(i, args.noise, args.device) for i in range(2)]
        estimate = budget175.preflight(arms, args.existing_bytes, disk=g.disk)
        check(all(estimate[k]['trainable_parameters'] == recipe.trainable for k in NAMES))
        obj = fresh(args.pin, tape, args.batch, False)
        obj['format'] = recipe.format
        stage = recipe.stage(0)

    def save(status, reason):
        resources()
        peak = torch.cuda.max_memory_allocated() if gpu else 0
        checkpoint(g, obj, arms, stage, args.noise, status, reason, peak, recipe=recipe)

    if not args.continuation:
        guard.stage('train')
        warmup(arms, obj, tape, resources)
        obj['epoch_start'] = g.elapsed
        save('running', 'calibrated')

    while True:
        epoch = obj['epoch']
        if recipe.begin_round is not None:
            recipe.begin_round(arms, epoch)
        selected = sources(epoch, tape.train_count)
        groups = selected[stage.order].reshape(-1, plan.B)
        start = obj['group']
        p = obj['progress']
        guard.stage('train')
        with stream175.prefetch(tape, groups[start:]) as batches:
            for rank, (records, decoding, waiting) in enumerate(batches, start):
                guard.stage('train')
                first = int(stage.order[rank*plan.B])
                begin = time.monotonic()
                obj['captions_seen'] += update_group(arms, stage, records, first, epoch,
                                                     args.batch, resources)
                if gpu:
                    torch.cuda.synchronize()
                cost = time.monotonic()-begin + waiting
                del records
                obj['group'] = done = rank+1
                check(arms[0].step == arms[1].step == plan.steps(epoch, done, args.batch))
                p['windows'] += plan.STEPS*plan.B
                p['training_s'] += cost
                p['wait_s'] += waiting
                p['decode_s'] += decoding
                p['times'].append(cost)
                del p['times'][:-16]
                pace = sum(p['times'])/len(p['times'])
                if done in (1, 4, 16):
                    obj['projected_s'] = int(g.elapsed+1.25*pace*(plan.GROUPS-done)+600)
                    if obj['projected_s'] >= guard.WALL:
                        save('time_stop', 'projection')
                        return 1
                if g.remaining <= guard.CHUNK or (g.elapsed >= TARGET and done < plan.GROUPS):
                    save('time_stop', 'training_limit')
                    return 1
                if args.pause_after and epoch*plan.GROUPS+done >= args.pause_after:
                    save('paused', 'intentional')
                    return 0
                if (epoch == 0 and done == 1) or g.since_save >= 600 or g.since_save+2*cost >= 1200:
                    save('running', 'training')

        if g.since_save >= 300:
            save('running', 'before_publication')
        stage = finish(arms, obj, stage, tape, g, resources, recipe=recipe)
        duration = obj['curve'][-1]['round_s']
        stop = g.elapsed + 1.25*max(1, duration) + 600 >= TARGET or obj['epoch'] >= recipe.rounds
        save('complete' if stop else 'running', 'schedule_limit' if stop else 'round')
        if stop:
            return 0


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    for k in ('manifest', 'noise', 'out'):
        p.add_argument('--'+k, type=Path, required=True)
    p.add_argument('--pin', required=True)
    p.add_argument('--archive', type=Path, help='approved original ZIP, read-only')
    p.add_argument('--project-root', type=Path, help='common local project root for read-only inputs')
    p.add_argument('--existing-bytes', type=int, required=True)
    p.add_argument('--disk-gb', type=int, choices=(22, 23), default=22,
                   help='23 requires local approval for 176 and a separate output')
    p.add_argument('--batch', type=int, required=True, choices=(8, 16, 32))
    p.add_argument('--device', required=True, choices=('cuda',))
    p.add_argument('--continue', dest='continuation', action='store_true')
    p.add_argument('--pause-after', type=int, default=0)
    args = p.parse_args()
    guard.preflight(args.pin)
    guard.stage('inputs')
    disk = args.disk_gb * 1_000_000_000
    check(0 <= args.existing_bytes <= budget175.max_existing(disk) and args.pause_after >= 0)
    check(args.out.absolute().parent == guard.RUNS and
          (args.out.name == '176-paired' or
           (disk == guard.DISK175 and args.out.name.startswith('175-pair'))))
    check(guard.RUNS in args.noise.absolute().parents and '..' not in args.noise.parts)
    tape = data175.Tape(args.manifest, archive=args.archive, project_root=args.project_root)
    check(tape.train_count >= plan.N and tape.media_bytes+guard._ordinary(tape.manifest)
          + guard._ordinary(args.noise) <= args.existing_bytes)
    noise_digest = guard._digest(args.noise)
    identity = tape.digest+':'+noise_digest
    with guard.Guard(args.out, args.pin, args.existing_bytes, identity,
                     continuation=args.continuation, gpu=True, slot=budget175.SLOT, disk=disk,
                     inputs=[tape.manifest], preserve={args.noise: noise_digest}) as g:
        return run(args, tape, g)


if __name__ == '__main__':
    sys.exit(guard.safe(main, diagnostic=True))
