"""Replay one repaired goal, including the discarded model's counterfactual."""
import argparse
import json
from pathlib import Path

import numpy as np

import spectrum
import spectrum_choice_worlds as env
import spectrum_demo as demo


def bits(board):
    return ''.join(map(str, board.astype('u1').ravel()))


def example(save=None):
    seed = 32640100
    memory, actual, start, goal, _ = env.setup(seed, 'broken')
    world = memory.world('target')
    prior = world.resolve(allow_transfer=True)
    initial = memory.dumps()
    readings = []

    def read(x, b):
        readings.append((b, x.copy()))
        return env.reply(actual, b, x)

    result = world.repair(start, goal, 32, read, reachable=True)
    if not (result.replaced and result.certified and result.plan.exact):
        raise ValueError('Expected a repaired exact plan')
    saved = memory.dumps()
    restored = spectrum.Memory.loads(saved).world('target').resolve()
    commands = result.plan.commands
    before = prior.forecast(start, commands)
    after = restored.forecast(start, commands)
    path = demo._replay(actual, start, commands)
    if (not np.array_equal(after, path) or not np.array_equal(after, result.forecast)
            or not np.array_equal(path[-1], goal) or np.array_equal(before, path)):
        raise ValueError('Unexpected trajectory after reload')
    if save is not None:
        with Path(save).open('xb') as handle:
            handle.write(saved)
    probes = []
    for cmd, board in readings:
        mismatch = board & (prior.links[..., cmd] ^ restored.links[..., cmd])
        probes.append(dict(command=cmd, board=bits(board), conflicts=bits(mismatch)))
    return dict(seed=seed, start=bits(start), goal=bits(goal), commands=''.join(map(str, commands)),
                before=list(map(bits, before)), after=list(map(bits, after)),
                actual=list(map(bits, path)), probes=probes, known=bits(prior.measured[..., 1]),
                initial_bytes=len(initial), final_bytes=len(saved))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--save', type=Path, help='Write a new restartable target memory')
    args = cli.parse_args()
    print(json.dumps(example(args.save), separators=(',', ':')))
