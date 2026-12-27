"""Native local replay of the integer picture model on prior development banks."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random

import numpy as np
from PIL import Image

from effect_rows import EffectTable
from picture_spectrum import Pictures, _mode
from picture_spectrum_run import PHOTO, letters, overlap, quickdraw


def _sample(row, seed):
    n = sum(k for _, k in row)
    rng = Random(seed)
    while True:
        r = rng.getrandbits((n-1).bit_length())
        if r < n:
            break
    for code, weight in row:
        if r < weight:
            return code
        r -= weight
    raise AssertionError('bad weight')


class Links:
    """Extend the learned local roles with a data-selected earlier readout."""
    def __init__(self, model, tag, exclude=None):
        self.model = model
        chosen = [j for j in model.examples[tag] if j != exclude]
        if not chosen:
            raise ValueError('empty training support')
        codes = [model.codes[j] for j in chosen]
        roles = [model._roles(row) for row in codes]
        self.slow, self.witnesses = {}, []
        law = EffectTable(('emit', 'joint'))
        for b in range(len(model.groups)):
            # Among outcomes unresolved by the previous role, which earlier
            # role distinguishes the largest number of disagreeing pairs?
            pairs = [(i, j) for i in range(len(codes)) for j in range(i)
                     if codes[i][b] != codes[j][b] and
                     (b == 0 or roles[i][b-1] == roles[j][b-1])]
            best = 0
            for k in range(b - 1):
                split = [(i, j) for i, j in pairs if roles[i][k] != roles[j][k]]
                if len(split) > best:
                    best = len(split)
                    self.slow[b] = k
                    i, j = split[0]
                    witness = (b, k, chosen[i], chosen[j], best)
            if best:
                self.witnesses.append(witness)
            for row, role in zip(codes, roles):
                for key in self._keys(b, role, True):
                    law.add(key, 'emit', row[b])
                    law.add(key, 'joint', (b, row[b], row[b+1] if b+1 < len(row) else -1))
        self.table = law.freeze()

    def _keys(self, b, roles, slow):
        if slow and b in self.slow:
            yield b, roles[b-1], roles[self.slow[b]]
        if b:
            yield b, roles[b-1]
        yield (b,)

    def produce(self, seed, slow, visible=None, erased=None):
        """Draw from blank or restore a supplied mask, clamping every visible bit."""
        out = self.model.template.copy()
        if visible is not None:
            mask = erased.ravel()
            out[~mask] = visible.ravel()[~mask]
        roles = []
        missing = 0
        for b, group in enumerate(self.model.groups):
            keep = sum(1 << j for j, i in enumerate(group)
                       if visible is not None and not mask[i])
            bits = sum(int(out[i]) << j for j, i in enumerate(group)) & keep
            if keep == (1 << len(group)) - 1:
                code = bits
            else:
                for key in self._keys(b, roles, slow):
                    if None in key:
                        continue
                    row = self.table.row(key, 'emit') or ()
                    compatible = [(x, n) for x, n in row if x & keep == bits]
                    if compatible:
                        break
                if not compatible:
                    # No supported completion. Zero-fill hidden bits and
                    # charge all unsupported positions separately.
                    missing += len(group) - keep.bit_count()
                    code = bits
                elif visible is None:
                    code = _sample(compatible, (seed << 16) + b)
                else:
                    code = max(compatible, key=lambda p: (p[1], -p[0]))[0]
                for j, i in enumerate(group):
                    out[i] = (code >> j) & 1
            roles.append(self.model.table.label((b, code)))
        return out.reshape(self.model.shape), missing


def _restore(links, held, slow):
    recon, masks = [], []
    report = Counter()
    for i, image in enumerate(held):
        # Same missing positions for every arm. No selection by ink or difficulty.
        r, c = divmod((5*i + 5) % 16, 4)
        mask = np.zeros((28, 28), dtype=bool)
        mask[r*7:r*7+7, c*7:c*7+7] = True
        damaged = image.copy()
        damaged[mask] = 0
        repaired, unknown = links.produce(0, slow, damaged, mask)
        report['erased_bits'] += int(mask.sum())
        report['unsupported_bits'] += unknown
        report['wrong_before'] += int(np.count_nonzero(damaged != image))
        report['wrong_after'] += int(np.count_nonzero(repaired != image))
        report['exact'] += int(np.array_equal(repaired, image))
        recon.append(repaired)
        masks.append(mask)
    return report, np.stack(recon), np.stack(masks)


def _scramble(bank):
    """Break donor co-occurrence within class while preserving each marginal."""
    a = bank.reshape(len(bank), -1)
    pos = np.arange(a.shape[1])
    return a[(np.arange(len(bank))[:, None] + pos) % len(bank), pos].reshape(bank.shape)


def _sheet(data, path):
    # Each row is one class, all attempts in seed order.
    n, k, h, w = data.shape
    tiled = data.transpose(0, 2, 1, 3).reshape(n*h, k*w)
    Image.fromarray((1 - tiled.astype(np.uint8)) * 255).save(path)


def _one(links, slow, tag, bank, held, judge, attempts):
    draws = np.stack([links.produce(seed, slow)[0] for seed in range(attempts)])
    report, recon, masks = _restore(links, held, slow)
    copies = [bool((bank == x).all(axis=(1, 2)).any()) for x in draws]
    names = [judge.read(x, tag[0]) for x in draws]
    return dict(
        tag=tag, repair=report, law=links.table.audit(), witnesses=links.witnesses,
        source_overlap=[overlap(x, bank) for x in draws],
        dev_overlap=[overlap(x, held) for x in draws],
        exact_copies=sum(copies), copied=copies, named_by_reader=names,
        named_without_copies=sum(name == tag[1] and not copied
                                 for name, copied in zip(names, copies)),
    ), draws, recon, masks


def replay(samples, out, n, dev, attempts):
    # All classes use identical budgets. The reader's examples are disjoint
    # from both the generative fits and the development set.
    samples = list(samples)
    tags = list(dict.fromkeys(t for _, t, _ in samples))
    if len(tags) < 2 or len({domain for domain, _ in tags}) != 1:
        raise ValueError('need at least two labels in one domain')
    order = [name for _, name in tags]
    banks = {tag: np.stack([x for d, t, x in samples if not d and t == tag]) for tag in tags}
    held = {tag: np.stack([x for d, t, x in samples if d and t == tag]) for tag in tags}
    if any(len(banks[t]) != 2*n or len(held[t]) != dev for t in tags):
        raise ValueError('training or development rows missing')
    labels = [t for t in tags for _ in range(n)]
    train = np.concatenate([banks[t][:n] for t in tags])
    reader = np.concatenate([banks[t][n:] for t in tags])
    judge, shared = Pictures(reader, labels), Pictures(train, labels)
    result = dict(training=sha256(train.tobytes()).hexdigest(),
                  reader=sha256(reader.tobytes()).hexdigest(),
                  development=sha256(np.stack(list(held.values())).tobytes()).hexdigest(),
                  grouped=shared.audit(), attempts=attempts, n=n, dev=dev, classes={},
                  totals={}, order=order)
    for rank, tag in enumerate(tags):
        bank, heldout = banks[tag][:n], held[tag]
        local = Pictures(bank, [tag]*n)
        control = Pictures(np.concatenate([bank if t == tag else _scramble(banks[t][:n])
                                            for t in tags]), labels)
        shifted = np.zeros_like(heldout)
        shifted[:, :, 1:] = heldout[:, :, :-1]
        row = dict(held_predictions=[shared.read(x, tag[0]) for x in heldout],
                   shifted_predictions=[shared.read(x, tag[0]) for x in shifted],
                   reader_on_humans=[judge.read(x, tag[0]) for x in heldout],
                   groups_local=local.groups, groups_scrambled=control.groups)
        outputs = {}
        for arm, model in [('joint', shared), ('local', local), ('scrambled', control)]:
            links = Links(model, tag)
            for slow, suffix in [(False, '_fast'), (True, '_slow')]:
                name = arm + suffix
                row[name], outputs[name], outputs[name + '_repair'], outputs['mask'] = (
                    _one(links, slow, tag, bank, heldout, judge, attempts))
                scores = result['totals'].setdefault(name, Counter())
                scores.update(row[name]['repair'])
                scores['recognized'] += row[name]['named_by_reader'].count(tag[1])
                scores['generated'] += attempts
                scores['copied'] += row[name]['exact_copies']
                scores['named_without_copies'] += row[name]['named_without_copies']
        # Refit only the consequence rows, retaining the discovered representation.
        row['omit_link_training_row'] = []
        for j in shared.examples[tag]:
            without = Links(shared, tag, exclude=j)
            images = np.stack([without.produce(i, True)[0] for i in range(attempts)])
            row['omit_link_training_row'].append(dict(
                training_index=j, changed_bits=(images != outputs['joint_slow']).sum(axis=(1, 2)).tolist()))
            outputs['omit_' + str(j)] = images
        np.savez_compressed(out / f'class-{rank:02d}.npz', **outputs)
        result['classes'][tag[1]] = row
    for suffix in ('fast', 'slow'):
        for arm in ('local', 'scrambled'):
            pair = Counter()
            for row in result['classes'].values():
                a = row['joint_' + suffix]
                b = row[arm + '_' + suffix]
                label = a['tag'][1]
                pair['fewer_errors'] += int(a['repair']['wrong_after'] < b['repair']['wrong_after'])
                pair['more_errors'] += int(a['repair']['wrong_after'] > b['repair']['wrong_after'])
                correct_a = a['named_by_reader'].count(label)
                correct_b = b['named_by_reader'].count(label)
                pair['recognized_more'] += int(correct_a > correct_b)
                pair['recognized_fewer'] += int(correct_a < correct_b)
            result['joint_vs_' + arm + '_' + suffix] = pair
    for key in ('joint_fast', 'joint_slow', 'local_fast', 'local_slow', 'scrambled_fast', 'scrambled_slow'):
        all_rows = []
        for rank in range(len(tags)):
            with np.load(out / f'class-{rank:02d}.npz', allow_pickle=False) as drawn:
                all_rows.append(drawn[key])
        _sheet(np.stack(all_rows), out / (key + '.png'))
    return result


def bitplanes(rgb):
    """Lossless planar bit encoding, not a grayscale surrogate."""
    if rgb.dtype != np.uint8 or rgb.shape != (3, 32, 32):
        raise ValueError('expected planar CIFAR RGB')
    return np.unpackbits(rgb[:, None], axis=1).reshape(24, 32, 32)


def rgb_image(planes):
    return np.packbits(planes.reshape(3, 8, 32, 32), axis=1)[:, 0].transpose(1, 2, 0)


def color_replay(folder, out, n, dev, attempts):
    """Use verified trusted CIFAR Python archives only. Pickles can execute code."""
    import pickle
    banks = []
    for batch, count in ((1, n), (2, dev)):
        with (folder / ('data_batch_' + str(batch))).open('rb') as f:
            data = pickle.load(f, encoding='bytes')
        y = np.asarray(data[b'labels'])
        selected = [(label, bitplanes(data[b'data'][i].reshape(3, 32, 32)))
                    for k, label in enumerate(PHOTO, 2) for i in np.flatnonzero(y == k)[:count]]
        if len(selected) != len(PHOTO)*count:
            raise ValueError('insufficient examples')
        banks.append(selected)
    train, held = banks
    tags = [(str(b), name) for name, _ in train for b in range(24)]
    x = np.concatenate([planes for _, planes in train])
    model = Pictures(x, tags)
    predictions = []
    for name, planes in held:
        readouts = [model.read(images, str(b)) for b, images in enumerate(planes)]
        predictions.append([name, _mode(Counter(v for v in readouts if v is not None))])
    # One shared partition across all bits. Reuse the seed for corresponding
    # bit planes, without claiming a learned joint color distribution.
    gallery, copies = [], []
    for name in PHOTO:
        references = [rgb_image(planes) for label, planes in train if label == name]
        line = []
        for seed in range(attempts):
            seen = [model.draw((str(b), name), seed)[0] for b in range(24)]
            picture = rgb_image(np.stack(seen))
            copies.append(any(np.array_equal(picture, r) for r in references))
            line.append(picture)
        gallery.append(np.concatenate(line, axis=1))
    Image.fromarray(np.concatenate(gallery)).save(out / 'color.png')
    return dict(training=sha256(x.tobytes()).hexdigest(), memory=model.audit(),
                development=sha256(np.stack([p for _, p in held]).tobytes()).hexdigest(),
                predictions=predictions, exact_copy=copies, order=PHOTO,
                attempts=attempts, train_per_label=n, dev_per_label=dev)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument('--quickdraw', type=Path)
    choice.add_argument('--letters', type=Path)
    choice.add_argument('--trusted-cifar', type=Path)
    p.add_argument('--train', type=int, default=8)
    p.add_argument('--dev', type=int, default=8)
    p.add_argument('--attempts', type=int, default=8)
    args = p.parse_args()
    if args.train < 2 or args.dev < 1 or args.attempts < 1:
        p.error('need two training examples, positive development and attempt counts')
    args.out.mkdir(parents=True, exist_ok=False)
    if args.trusted_cifar:
        result = color_replay(args.trusted_cifar, args.out, args.train, args.dev, args.attempts)
    else:
        loader = quickdraw if args.quickdraw else letters
        samples = loader(args.quickdraw or args.letters, 2*args.train, args.dev)
        result = replay(samples, args.out, args.train, args.dev, args.attempts)
    (args.out / 'report.json').write_text(json.dumps(result, sort_keys=True) + '\n')


if __name__ == '__main__':
    main()
