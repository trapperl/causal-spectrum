"""Original four-switch renderer and evaluation, separate from byte learning."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from jepa import world
from switch_spectrum import Switches


# Input hashes published in jepa/results/four-switches.json at step 320.
EXPECTED = {
    11: '9978061950b46f4b3bb53159a76e122b6bf85313746413b66b8474e8886d4bdd',
    22: '6b3831ca0c6a178875e646c6703dc967575d6ac5a0c3a6db043e49efe7f39a18',
    33: '31776381dbb46de5050c5827d8cdc2f97e2335819c6a5547492c8c59e22bf9f2',
    44: 'f96c78a227c125b3c3632f823cc218eccbf705835afba4880bdb28863e93586c',
    55: '2c78403a89c88f737e84accf5f21c8df511e1980029397600b82faa60b68f816',
}


def camera(raw):
    """External simulator boundary. Fixed affine ADC over the renderer range."""
    gray = np.rint(128 + 64 * raw)
    if gray.min() < 0 or gray.max() > 255:
        raise ValueError('camera out of range')
    return gray.astype(np.uint8)


def training(seed, steps=320):
    rng = np.random.default_rng(seed + 10000)
    layouts = world.split_layouts()['train']
    frames, panels, digest = [], [], sha256()
    for _ in range(steps):
        h, f = world.train_batch(rng, layouts, 64)
        digest.update(h)
        digest.update(f)
        frames.append(camera(h))
        panels.append(camera(f))
    return np.concatenate(frames), np.concatenate(panels), digest.hexdigest()


def score(prediction, truth):
    if prediction.shape != truth.shape:
        raise ValueError('unaligned predictions')
    right = (prediction == truth).sum(axis=0)
    ties = (prediction == 0).sum(axis=0)
    return dict(correct=int(right.sum()), ties=int(ties.sum()), trials=int(truth.size),
                twice_credit=int((2*right + ties).sum()), per_button=right.tolist())


def run(seed, scenes, truth):
    h, f, digest = training(seed)
    if digest != EXPECTED[seed]:
        raise ValueError('original training input digest did not reproduce')
    checkpoints = {}
    for step in (80, 320):
        example = slice(0, step*64)
        learner = Switches(h[example], f[example])
        pooled = Switches(h[example], f[example], pooled=True)
        report = dict(memory=learner.table.audit(), pooled_memory=pooled.table.audit(),
                      learned=[len(g) for g in learner.groups],
                      witnesses=learner.witnesses,
                      scores={name: score(learner.predict(scene), truth)
                              for name, scene in scenes.items()},
                      no_group=score(pooled.predict(scenes['full']), truth))
        if report['scores']['blank']['twice_credit'] != truth.size:
            raise AssertionError('unbalanced hidden-cue score')
        checkpoints[step] = report
    return dict(seed=seed, input_sha256=digest, checkpoints=checkpoints,
                groups=learner.groups, probes=learner.probes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    raw, _ = world.panel(world.split_layouts()['test'], 1731)
    neutral = raw[:, -1:, :]
    scenes = {key: camera(neutral + gain * (raw - neutral))
              for key, gain in [('full', 1), ('half', 0.5), ('quarter', 0.25), ('blank', 0)]}
    truth = np.tile(world.STATES.astype(np.int8), (128, 1))
    records = [run(seed, scenes, truth) for seed in EXPECTED]
    args.out.mkdir(parents=True, exist_ok=False)
    results = dict(metric='integer response sign, ties receive half credit',
                   numpy=np.__version__, records=records)
    (args.out / 'summary.json').write_text(json.dumps(results, separators=(',', ':')) + '\n')


if __name__ == '__main__':
    main()
