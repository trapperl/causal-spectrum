"""129. Independent CPU measurements and an untrained practice comparison."""
import json

import numpy as np

import motion129 as motion
import world129 as world


def rollouts(start, commands, truth, maps):
    """Count mismatches by world, candidate and trajectory, with no teacher forcing.

    start and commands have leading axes (world, trajectory). The true links
    are shared across both axes of alternatives, while a proposed map is
    shared only across trajectories. All counts are returned before reduction.
    """
    n = world.N
    batch, paths = start.shape[:2]
    if (start.shape != (batch, paths, n, n)
            or commands.shape != (batch, paths, world.HORIZON)
            or truth.shape != (batch, n, n, 2)
            or maps.ndim != 5 or maps.shape[0] != batch or maps.shape[2:] != (n, n, 2)
            or not np.isin(commands, (0, 1)).all()):
        raise ValueError('Invalid forecast shapes or commands')
    actual = start
    predicted = start[:, None]
    errors = np.zeros((batch, maps.shape[1], paths), np.int64)
    for t, b in enumerate(commands.transpose(2, 0, 1)):
        actual = motion.step_np(actual, truth[:, None], b)
        predicted = motion.forecast_np(predicted, maps[:, :, None], b[:, None])
        if t == 0:
            moved = (actual != start)[:, None]
            forecast = predicted != start[:, None]
            hit = (moved & forecast).sum((-2, -1))
            union = (moved | forecast).sum((-2, -1))
        last = (predicted != actual[:, None]).sum((-2, -1))
        errors += last
    return dict(errors=errors, last=last, first_hit=hit, first_union=union)


def neighbors(known, positive):
    """Vote independently per command, with one extra vote for each value."""
    votes = np.stack((known & positive, known), axis=-1).astype(np.int16)
    totals = np.zeros_like(votes)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                weight = 1 if dy*dx else 2
                totals += weight*np.roll(votes, (dy, dx), axis=(-4, -3))
    p = (totals[..., 0]+1)/(totals[..., 1]+2)
    return np.where(known, positive, p).astype(np.float32)


def _measure(boards, commands, labels):
    reply = motion.step_np(boards, labels[:, None], commands)
    return motion.observed_np(boards, commands), motion.read_np(boards, reply, commands)


def practice(split, index=129, batch=64):
    """Use every response for a practice ceiling inaccessible to a real chooser."""
    if split not in ('smoke', 'stress'):
        raise ValueError('Practice generators only')
    import menu129
    e = world.episode(split, index, batch)
    masks, bits = _measure(e.boards[:, :4], e.bits[:, :4], e.labels)
    known, positive = masks.any(1), bits.any(1)
    prior = neighbors(known, positive)
    panels, commands, choices = menu129.make_np(known, prior, split, index)
    # All legitimate policies have selected their question before this point.
    placed, readings = _measure(panels, commands, e.labels)
    covered = known[:, None] | placed
    measured = positive[:, None] | readings
    maps = neighbors(covered, measured) >= .5
    if not np.array_equal(maps & covered, e.labels[:, None] & covered):
        raise ValueError('False certificate')
    raw = rollouts(e.start[:, None], e.commands[:, None], e.labels, maps)
    rows = np.arange(batch)
    def result(k):
        errors = raw['errors'][rows, k, 0]
        last = raw['last'][rows, k, 0]
        return dict(mean_errors=float(errors.mean()), mean_last=float(last.mean()),
                    exact_paths=int((errors == 0).sum()),
                    cell_accuracy=float(1-errors.mean()/(world.N**2*world.HORIZON)))
    controls = {key: result(choices[key]) for key in ('count', 'variance', 'random')}
    best = raw['errors'][:, :, 0].argmin(1)
    return dict(practice=split, index=index, worlds=batch, candidates=panels.shape[1],
                controls=controls, impossible_oracle_all_replies_and_future=result(best))


if __name__ == '__main__':
    print(json.dumps([practice(s) for s in ('smoke', 'stress')], indent=2))
