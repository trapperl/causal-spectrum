"""Local CPU runner. No network, old checkpoints, or reserved test banks."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from string import ascii_uppercase, ascii_lowercase
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from picture_spectrum import Pictures

ANIMALS = 'bird cat dog frog horse elephant fish giraffe rabbit butterfly'.split()
PHOTO = 'bird cat deer dog frog horse'.split()


def rabbits(path):
    """Only the ten 'Closest' human tiles of the repository's published pairs."""
    sheet = np.asarray(Image.open(path).convert('RGB'))
    if sheet.shape != (274, 1270, 3):
        raise ValueError('expected results/pictures/rabbit-closest.png')
    for i in range(10):
        x = 70 + 120 * i
        tile = sheet[128:240, x:x+112]
        bits = tile[::4, ::4, 0]
        if not (np.isin(bits, [0, 255]).all() and
                (tile == bits.repeat(4, 0).repeat(4, 1)[:, :, None]).all()):
            raise ValueError('unexpected tile')
        yield i >= 8, ('published', 'rabbit'), bits == 0


def glyphs():
    """Render actual font outlines. Reserve the Open Sans family for evaluation."""
    for file in ('DejaVuSans.ttf', 'DejaVuSerif.ttf', 'LiberationSans-Regular.ttf',
                 'LiberationSerif-Regular.ttf', 'OpenSans-Regular.ttf'):
        font = ImageFont.truetype(file, 22)
        for ch in ascii_uppercase:
            canvas = Image.new('1', (28, 28))
            ImageDraw.Draw(canvas).text((14, 14), ch, fill=1, font=font, anchor='mm')
            yield file.startswith('OpenSans'), ('glyph', ch), np.asarray(canvas)


def letters(path, train, dev):
    with np.load(path, allow_pickle=False) as banks:
        for split, count in [('train', train), ('dev', dev)]:
            data, labels = banks[split + '_x'], banks[split + '_y']
            for k, name in enumerate(ascii_uppercase + ascii_lowercase):
                for i in np.flatnonzero(labels == k)[:count]:
                    yield split == 'dev', ('letter', name), data[i]


def quickdraw(folder, train, dev):
    if train > 70000 or dev > 400:
        raise ValueError('outside the original training and development ranges')
    for i, name in enumerate(ANIMALS):
        x = np.load(folder / (name + '.npy'), mmap_mode='r', allow_pickle=False)
        if x.dtype != np.uint8 or len(x) < 1400 + train:
            raise ValueError('expected full Quick Draw arrays')
        order = np.random.default_rng(i).permutation(len(x))
        for start, count in ((1400, train), (1000, dev)):
            for j in order[start:start + count]:
                yield start == 1000, ('sketch', name), x[j].reshape(28, 28) >= 100


def photos(folder, train, dev):
    """Only explicitly trusted local CIFAR-10 Python batches. Pickles can run code."""
    import pickle
    for split, count in [(1, train), (2, dev)]:
        with (folder / ('data_batch_' + str(split))).open('rb') as source:
            batch = pickle.load(source, encoding='bytes')
        labels = np.asarray(batch[b'labels'])
        for k, name in enumerate(PHOTO, start=2):
            for j in np.flatnonzero(labels == k)[:count]:
                raw = batch[b'data'][j].reshape(3, 32, 32)[:, 2:30, 2:30]
                if raw.dtype != np.uint8:
                    raise ValueError('expected CIFAR-10 bytes')
                yield split == 2, ('photo', name), raw.sum(axis=0) < 3 * 128


def digest(items):
    h = sha256()
    for tag, image in items:
        h.update(json.dumps(tag).encode('utf8'))
        h.update(np.asarray(image, dtype=np.uint8).tobytes())
    return h.hexdigest()


def overlap(image, bank):
    both = (image & bank).sum(axis=(1, 2))
    either = (image | bank).sum(axis=(1, 2))
    return int(((both * 10000) // np.maximum(either, 1)).max())


def scores(model, dev):
    by_domain = {}
    for i, (tag, x) in enumerate(dev):
        domain, name = tag
        d = by_domain.setdefault(domain, Counter())
        d['total'] += 1
        prediction = model.read(x, domain)
        d['correct'] += int(prediction == name)
        d['abstain'] += int(prediction is None)
        shifted = np.zeros_like(x)
        shifted[:, 1:] = x[:, :-1]
        d['shift_right_correct'] += int(model.read(shifted, domain) == name)
        if model.groups:
            b = i % len(model.groups)
            restored = model.restore(x, tag, b)
            d['restored_answers'] += int(restored is not None)
            d['restored_exact'] += int(restored is not None and np.array_equal(restored, x))
    return by_domain


def gallery(sheet, tags, output):
    """Encode binary pixels as horizontal runs. No image resizing or synthesis."""
    width, height = 120 + 122 * len(sheet[0]), 64 + 118 * len(tags)
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
             f'viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<g font-family="sans-serif" font-size="14" fill="#172c44">',
             '<text x="10" y="20">All draws, in order. Each pair uses the same starting seed.</text>']
    for col in range(len(sheet[0])):
        name = "Independent" if col % 2 else "Linked"
        lines.append(f'<text x="{124+122*col}" y="48">{name} {col//2}</text>')
    for r, (task, name) in enumerate(tags):
        y = 64 + 118 * r
        lines.append(f'<text x="10" y="{y+52}">{escape(task)}</text>')
        lines.append(f'<text x="10" y="{y+72}" font-weight="bold">{escape(name)}</text>')
        for c, image in enumerate(sheet[r]):
            runs = []
            for i, row in enumerate(image.tolist()):
                j = 0
                while j < len(row):
                    if row[j]:
                        k = j
                        while j < len(row) and row[j]:
                            j += 1
                        runs.append(f'M{k} {i}h{j-k}v1H{k}Z')
                    else:
                        j += 1
            lines.append(f'<path fill="#101010" transform="translate({120+122*c} {y}) scale(4)" '
                         f'd="{"".join(runs)}"/>')
    output.write_text('\n'.join(lines + ['</g></svg>', '']), encoding='utf8')


def study(records, destination, attempts=2, width=6):
    """Save every generated image and its source choices in a fresh directory."""
    train, dev = [], []
    for held, tag, image in records:
        if image.shape != (28, 28) or image.dtype.kind not in 'bui' or not np.isin(image, [0, 1]).all():
            raise ValueError('expected 28 by 28 binary data')
        (dev if held else train).append((tag, image))
    if not train or not dev or attempts < 1:
        raise ValueError('need training and development data and positive attempts')
    tags, images = zip(*train)
    x = np.stack(images).astype(np.uint8)
    if set(tag for tag, _ in dev) - set(tags):
        raise ValueError('development tag missing from training')
    result = dict(training_sha256=digest(train), development_sha256=digest(dev),
                  training_rows=len(tags), development_rows=len(dev), width=width,
                  train_tags=tags, scores={}, attempts=[])
    for name in ('single', 'shuffled'):
        alternative = Pictures(x, tags, width, control=name)
        result['scores'][name] = scores(alternative, dev)
        del alternative
    if len({tag[0] for tag in tags}) > 1:
        separate = {}
        for domain in sorted({tag[0] for tag in tags}):
            indices = [i for i, tag in enumerate(tags) if tag[0] == domain]
            local = Pictures(x[indices], [tags[i] for i in indices], width)
            separate.update(scores(local, [row for row in dev if row[0][0] == domain]))
            del local
        result['scores']['separate'] = separate
    model = Pictures(x, tags, width)
    result['scores']['joint'] = scores(model, dev)
    result['memory'] = model.audit()
    samples = []
    for tag in sorted(set(tags)):
        parent = x[model.examples[tag]]
        for seed in range(attempts):
            linked, trace = model.draw(tag, seed)
            independent, _ = model.draw(tag, seed, independent=True)
            samples.extend([linked, independent])
            result['attempts'].append(dict(tag=tag, seed=seed, source_rows=trace,
                exact_copy=bool(np.any((parent == linked).all(axis=(1, 2)))),
                nearest_per_10000=overlap(linked, parent),
                independent_nearest_per_10000=overlap(independent, parent),
                link_changed_bits=int((linked != independent).sum())))
    tag = tags[0]
    if len(model.examples[tag]) > 1:
        without = Pictures(x[1:], tags[1:], width)
        result['remove_row_zero'] = dict(tag=tag,
            changed_bits=[int((model.draw(tag, i)[0] != without.draw(tag, i)[0]).sum())
                          for i in range(attempts)])
    destination.mkdir(parents=True, exist_ok=False)
    sheet = np.asarray(samples).reshape(-1, attempts * 2, 28, 28)
    tiles = sheet.transpose(0, 2, 1, 3).reshape(-1, attempts * 2 * 28)
    Image.fromarray((1 - tiles) * 255).save(destination / 'all.png')
    gallery(sheet, sorted(set(tags)), destination / 'picture_spectrum_gallery.svg')
    (destination / 'audit.json').write_text(json.dumps(result, sort_keys=True) + '\n')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--rabbits', type=Path)
    p.add_argument('--glyphs', action='store_true')
    p.add_argument('--letters', type=Path)
    p.add_argument('--quickdraw', type=Path)
    p.add_argument('--trusted-cifar', type=Path)
    p.add_argument('--train', type=int, default=8)
    p.add_argument('--dev', type=int, default=2)
    p.add_argument('--attempts', type=int, default=2)
    p.add_argument('--width', type=int, default=6)
    args = p.parse_args()
    if args.rabbits and args.quickdraw:
        p.error('published rabbits may overlap Quick Draw')
    if args.letters and args.glyphs:
        p.error('installed fonts may overlap the letters bank')
    if args.train < 1 or args.dev < 1:
        p.error('counts must be positive')
    records = []
    if args.rabbits:
        records.extend(rabbits(args.rabbits))
    if args.glyphs:
        records.extend(glyphs())
    for loader, source in [(letters, args.letters), (quickdraw, args.quickdraw),
                           (photos, args.trusted_cifar)]:
        if source:
            records.extend(loader(source, args.train, args.dev))
    result = study(records, args.out, args.attempts, args.width)
    print(json.dumps(dict(scores=result['scores'], memory=result['memory']['table']), indent=2))


if __name__ == '__main__':
    main()
