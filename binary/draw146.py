"""Free drawings for experiment 146. No selection or conditioning on test pixels."""

from hashlib import sha256

import numpy as np

from binary import strokes146 as strokes
from binary.judge146 import make_judge, K

MODES = strokes.MODES
MAIN = MODES.index("aligned")


def _score(hits):
    """Keep matched wins and losses. Equal weight per species by construction."""
    hits = np.asarray(hits, dtype=bool)
    gains = {}
    for i, key in enumerate(MODES):
        if i == MAIN:
            continue
        gained = int((hits[MAIN] & ~hits[i]).sum())
        lost = int((hits[i] & ~hits[MAIN]).sum())
        gains[key] = dict(gained=gained, lost=lost, net=gained-lost)
        if hits.ndim == 3:
            delta = hits[MAIN].mean(axis=1) - hits[i].mean(axis=1)
            helped, hurt = int((delta > 0).sum()), int((delta < 0).sum())
            gains[key].update(animals_helped=helped, animals_hurt=hurt,
                              animal_se=float(delta.std(ddof=1)/np.sqrt(len(delta))),
                              animal_sign_p=strokes.sign_p(helped, hurt),
                              sign_p=strokes.sign_p(gained, lost))
    return dict(attempts_per_method=hits[0].size,
                right={key: int(v.sum()) for key, v in zip(MODES, hits, strict=True)}, gains=gains)


def _sheet(path, drawings, hits):
    """Show the first three paired attempts per animal, regardless of scores."""
    from PIL import Image, ImageDraw, ImageFont

    paper, ink, teal = "#f3f5f6", "#172c3b", "#006955"
    names = ("Local only", "Target pooled", "Nine animals", "Shuffled")
    im = Image.new("RGB", (1252, 1210), paper)
    pen = ImageDraw.Draw(im)

    def text(x, y, s, size, color=ink):
        pen.text((x, y), s, font=ImageFont.load_default(size), fill=color)

    text(26, 17, "146   /   Drawing a new animal from 32 examples", 32)
    text(27, 65, "First three attempts per method. The same random thresholds are used across each row.", 18)
    for i, name in enumerate(names):
        x = 145 + i*275
        color = teal if i == MAIN else ink
        pen.rectangle((x, 111, x+264, 165), color)
        text(x+10, 126, name, 19, "white")
        text(x+177, 129, f"{int(hits[i].sum())}/{hits[i].size}", 15, "white")
    for j, animal in enumerate(strokes.ANIMALS):
        y = 176 + 97*j
        text(22, y+31, animal.capitalize(), 19)
        for i, images in enumerate(drawings[j]):
            for k, a in enumerate(images[:3]):
                tile = Image.fromarray(255*(1-a)).resize((84, 84), Image.Resampling.NEAREST)
                im.paste(tile, (145+i*275+k*90, y))
    text(25, 1158, "Header scores count all attempts recognized by a separate 15-neighbor judge. Blanks and ties count as misses.", 17)
    im.save(path)


def run(folder, out, smoke=False):
    train, test, sizes, donors = strokes.load_split(folder, smoke)
    judge = make_judge(folder, smoke)
    n, seed = (6, 146100) if smoke else (80, 146200)
    pools = [strokes._counts(strokes.contexts(x[:donors]), x[:donors], strokes.CODES) for x in train]
    total = np.sum(pools, axis=0)
    names = strokes.ANIMALS
    human = judge.predict(np.concatenate(test)).reshape(len(names), -1)
    report = dict(seed_base=seed, neighbors=K, modes=list(MODES), judge_indices=[1040, 1072] if smoke
                  else [71656, 75752], human_total=human.size, human_right=int(
                      (human == np.arange(len(names))[:, None]).sum()), by_size={})
    for size in sizes:
        each, examples, outcomes = {}, [], []
        digest = sha256()
        for i, name in enumerate(names):
            # Reuse the same thresholds between budgets as well as methods.
            rng = np.random.default_rng(seed+i)
            uniforms = rng.integers(strokes.SCALE, size=(n, 28, 28), dtype=np.int64)
            target = train[i][:size]
            batch = strokes.draw(target, total-pools[i], uniforms)
            digest.update(batch.tobytes())
            labels = judge.predict(batch.reshape(-1, 28, 28)).reshape(len(MODES), n)
            hits = labels == i
            outcomes.append(hits)
            examples.append(batch[:, :3].copy())
            taught = {a.tobytes() for a in target.astype(np.uint8)}
            row = _score(hits)
            row["human_right"] = int((human[i] == i).sum())
            row["attempts"] = {}
            for j, key in enumerate(MODES):
                raw = [a.tobytes() for a in batch[j]]
                row["attempts"][key] = dict(blank=int((batch[j].sum((1, 2)) == 0).sum()),
                    duplicates=n-len(set(raw)), target_copies=sum(a in taught for a in raw),
                    rejected=int((labels[j] < 0).sum()))
            each[name] = row
        hits = np.stack(outcomes, axis=1)
        result = _score(hits)
        report["by_size"][str(size)] = dict(**result, each=each, digest=digest.hexdigest())
        if size == 32:
            _sheet(out/"drawings.png", examples, hits)
            report["at_32"] = strokes.decision(result["gains"], "net")
    return report
