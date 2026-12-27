"""Matched Listening Lab sensor test. Only this evaluator owns physics and FP."""
import json
import numpy as np

import av_world
import identify_check
import listen_world
import link_spectrum_ear as ear
from pend_discover import step, LENGTHS
from trio_arm import NOMINAL

SEED = 720415
LAYOUTS = 24
TURN = 1 << 20


def paired(rng, rig, n):
    """Reuse Listening Lab sound, motor and reset distributions.

    Both branches have identical state and command. Instruments return signed
    integer ticks. Neither source labels nor absolute poses enter ear.fit.
    """
    params = NOMINAL if rig is None else rig.body()
    i = rng.permutation(n)
    site, side, intensity = i % 2, 1 - 2*((i // 2) % 2), rng.random(n)
    if rig is None:
        hit, speaker = av_world.knock(rng, site, side, intensity), None
    else:
        hit, speaker = listen_world.render(rng, rig, site, side, intensity)
    initial = rng.uniform(-1., 1., (n, 4))*[.08, .07, .8, 1.]
    u = rng.integers(-20, 21, n) / 4.
    now = step(params, LENGTHS, initial, 0.)
    impulse = av_world.impulse(site, side, intensity)
    kicked = identify_check.strike(now, site, impulse, np.full(n, params[0]))
    def instrument(state):
        return np.rint(step(params, LENGTHS, state, u)[:, :2] * TURN / np.pi / 2).astype('i8')
    return hit, speaker, instrument(kicked) - instrument(now), i


def practice(rng, rig, n):
    hit, speaker, change, i = paired(rng, rig, n)
    if rig is not None:
        decoy = (i % 8) >= 4
        hit[decoy] = speaker[decoy]
        change[decoy] = 0
    noise = av_world.noise(rng, n)
    return ear.fit(np.concatenate([hit, noise]), np.concatenate([change, np.zeros_like(change)]))


def measure(hit, speaker, change):
    # Exact copies are bit-identical to hits and have a zero physical effect.
    error = abs(hit - change).sum(axis=1)
    magnitude = abs(change).sum(axis=1)
    useful = error < magnitude
    ignored = ~np.any(speaker, axis=1)
    copy_ignored = ~np.any(hit, axis=1)
    return dict(samples=len(hit), hit_abs_error=int(error.sum()),
                decoy_abs_error=int(abs(speaker).sum()), silent_hit_error=int(magnitude.sum()),
                improves_on_silence=int(useful.sum()), ignores_decoy=int(ignored.sum()),
                improves_and_ignores=int((useful & ignored).sum()),
                ignores_exact_copy=int(copy_ignored.sum()),
                improves_and_ignores_copy=int((useful & copy_ignored).sum()))


def run():
    from collections import Counter
    rng = np.random.default_rng(SEED)
    frozen = practice(rng, None, 1024)
    scores = {key: Counter() for key in ('frozen', 'adapted', 'one_probe')}
    witnesses = []
    changed = Counter()
    for index in range(LAYOUTS):
        rig = listen_world.layout(rng, index)
        model = practice(rng, rig, 96)
        hit, speaker, change, _ = paired(rng, rig, 8)
        x = np.concatenate([hit, speaker])
        full = model.predict(x)
        one = model.predict(x, representative=True)
        changed['hit'] += int(np.any(full[:8] != one[:8], axis=1).sum())
        changed['speaker'] += int(np.any(full[8:] != one[8:], axis=1).sum())
        for key, answers in [('frozen', frozen.predict(x)), ('adapted', full), ('one_probe', one)]:
            scores[key].update(measure(answers[:8], answers[8:], change))
        witnesses.append(model.audit())
    return dict(seed=SEED, layouts=LAYOUTS, paired_practice_per_layout=96,
                extra_quiet_per_layout=96, fresh_pairs_per_layout=8,
                scores=scores, changed_by_probe_voting=changed,
                merged_probes=sum(w['merged'] for w in witnesses), first_layout=witnesses[0])


if __name__ == '__main__':
    print(json.dumps(run(), indent=2))
