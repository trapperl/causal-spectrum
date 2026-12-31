"""Fresh paired JEPA with common observable changes and no caption side channel."""
import argparse
from functools import partial
from pathlib import Path
import sys

import numpy as np
import torch

if __package__:
    from . import budget175, compare, continue174, data175, growing, guard, learner
    from . import metrics183, protocol183 as plan, signal183, train175 as paired
else:
    import budget175, compare, continue174, data175, growing, guard, learner
    import metrics183, protocol183 as plan, signal183, train175 as paired


check = guard.check


class Stage(continue174.Stage):
    def __init__(self, epoch):
        super().__init__(epoch)
        self.bank = plan.Bank(epoch, self.order)


class Enhanced(growing.GrowingArm):
    readout_bytes = plan.READOUT_BYTES

    def evidence(self, x, s, t, h, mode, training):
        return super().evidence(x, s, torch.zeros_like(t), h, mode, training)

    def publish(self, bank, errors, resources=lambda: None):
        check(isinstance(bank, plan.Bank))
        growth = super().publish(bank, errors, resources)
        check(growth['unfunded_vectors'] == 0)
        return growth


def arm(index, library, device, tiny=False):
    check(index in (0, 1) and Enhanced.readout_bytes // growing.CHARGE == plan.CAPACITY)
    factory = partial(signal183.JEPA, tiny=tiny)
    a = (Enhanced(library, device, factory=factory) if index else
         learner.Arm(False, library, device, factory=factory))
    a.paired = True
    return a


def begin_round(arms, epoch):
    for a in arms:
        check(len(a.optimizer.param_groups) == 1)
        a.optimizer.param_groups[0]['lr'] = plan.learning_rate(epoch)


def load(stream):
    obj = paired.load(stream, expected_format=plan.FORMAT)
    check(obj['batch'] == plan.BATCH and obj['train_count'] == paired.plan.N
          and 0 <= obj['epoch'] <= plan.ROUNDS)
    return obj


def _arrays(tensors):
    return tuple(learner.array(t) for t in tensors)


@torch.no_grad()
def evaluate(arms, tape, resources):
    """Fixed observable targets, plus legacy latent diagnostics on the same rows."""
    start, stop = tape.train_count, len(tape)
    check(start == paired.plan.N and 0 < stop-start <= 400 and arms[0].step == arms[1].step)
    panel = metrics183.Panel()
    tallies = [{}, {}]
    for first in range(start, stop, 4):
        parts = [data175.windows(tape.read(j), np.array([0, 24]), np.array([8, 8]))
                 for j in range(first, min(stop, first+4))]
        batch = tuple(np.concatenate(v) for v in zip(*parts))
        x, s, _, _, y, audio = arms[0].tensors(batch)
        # The predictor receives only history and delay. The actual caption
        # can enter its target diagnostics but never the visible inputs.
        visible = batch[0], batch[1], np.zeros_like(batch[2]), batch[3]
        predictions = []
        for a, tally in zip(arms, tallies):
            codes, _ = a.forecast(visible)
            pred = torch.as_tensor(codes, device=x.device)
            predictions.append(_arrays(a.model.forecast_signal(pred, x[:, -1], s[:, -1])))
            text = torch.as_tensor(batch[2], device=x.device)
            target = learner.array(a.model.target.packets(y, audio, text))
            carry = learner.array(a.model.target.packets(x[:, -1], s[:, -1], text)[:, :2])
            diag = dict(pred=codes, target=target, carry=carry)
            compare.accumulate(tally, batch, lambda *_: diag)
            resources()
        truth = signal183.features(y, audio)
        last = signal183.features(x[:, -1], s[:, -1])
        history = signal183.features(x.flatten(0, 1), s.flatten(0, 1))
        mean = tuple(z.reshape(len(x), data175.PAST, -1).mean(1) for z in history)
        panel.add(_arrays(truth), _arrays(last), _arrays(mean), *predictions)
    row = {name: compare.summary(t) for name, t in zip(paired.NAMES, tallies)}
    row['observable'] = plan.decide(panel.summary(), arms[0].step)
    check(all(r['records'] == stop-start for r in row.values()))
    row['learning_rate'] = arms[0].optimizer.param_groups[0]['lr']
    return row


RECIPE = paired.Recipe(plan.FORMAT, arm, Stage, evaluate, signal183.TRAINABLE,
                       plan.ROUNDS, begin_round)


def main():
    p = argparse.ArgumentParser(allow_abbrev=False)
    for key in ('manifest', 'noise', 'out', 'archive', 'project-root'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--pin', required=True)
    p.add_argument('--existing-bytes', type=int, required=True)
    p.add_argument('--disk-gb', type=int, choices=(25,), required=True)
    p.set_defaults(continuation=False, pause_after=0, batch=plan.BATCH, device='cuda')
    args = p.parse_args()
    guard.preflight(args.pin)
    guard.stage('inputs')
    disk = guard.DISK183
    check(args.disk_gb*1_000_000_000 == disk and
          0 <= args.existing_bytes <= budget175.max_existing(disk))
    check(args.out.absolute() == guard.RUNS/'183-paired' and not args.out.exists())
    check(args.noise.absolute() == guard.RUNS/'183-check'/'noise.so')
    check(args.manifest.absolute() == guard.RUNS/'183-manifest.jsonl')
    tape = data175.Tape(args.manifest, archive=args.archive, project_root=args.project_root)
    check(tape.train_count == paired.plan.N and len(tape) == paired.plan.N+400)
    check(tape.media_bytes + guard._ordinary(tape.manifest) +
          guard._ordinary(args.noise) <= args.existing_bytes)
    noise_digest = guard._digest(args.noise)
    identity = tape.digest + ':' + noise_digest
    with guard.Guard(args.out, args.pin, args.existing_bytes, identity, gpu=True,
                     slot=budget175.SLOT, disk=disk, inputs=[tape.manifest],
                     preserve={args.noise: noise_digest}) as g:
        return paired.run(args, tape, g, recipe=RECIPE)


if __name__ == '__main__':
    sys.exit(guard.safe(main, diagnostic=True))
