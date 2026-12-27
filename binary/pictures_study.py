"""Train and score the picture memories, and save every attempt at one animal.

  pictures_study.py letters LETTERS.npz OUT        made by letters_data.py
  pictures_study.py sketches FOLDER OUT [ANIMAL]   ten Quick, Draw! .npy files
  pictures_study.py photos CIFAR_FOLDER OUT        CIFAR-10, python version

Needs PyTorch with a GPU, NumPy and Pillow.
"""

import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from picture_memory import Memory

ANIMALS = "bird cat dog frog horse elephant fish giraffe rabbit butterfly".split()
TRIES, KEEP = 80, 10


def average_picture(x, y, vx, vy, kinds):
    """Control: match each picture to the nearest average picture."""
    x, vx = x.reshape(len(x), -1), vx.reshape(len(vx), -1).float()
    mean = torch.stack([x[y == k].float().mean(0) for k in range(kinds)])
    return torch.cdist(vx, mean).argmin(1)


def nudged(m, x, moves, batch=1000):
    """Read the picture in place and moved by one dot. Keep the best score."""
    return torch.stack([m.read(torch.roll(x, v, (1, 2)), batch) for v in moves]).max(0).values


def share(a, b):
    return (a == b).float().mean().item()


def cost(m, start):
    used = [int((a > 0).sum()) for a in m.all]
    return dict(seconds_to_learn=round(time.time()-start, 1), counters=sum(a.numel() for a in m.all)*2,
                patterns_seen=sum(used), peak_gpu_gb=round(torch.cuda.max_memory_allocated()/1e9, 1))


def letters(path, out):
    d = np.load(path, allow_pickle=False)
    get = lambda k: torch.tensor(d[k]).cuda()
    x, y, vx, vy = get("train_x").int(), get("train_y"), get("test_x").int(), get("test_y")
    moves = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)]
    def read(m):
        s = nudged(m, vx, moves)
        return torch.logaddexp(s[:, :26], s[:, 26:]).argmax(1)    # capital or small
    start = time.time()
    m = Memory(52, 16).learn(x, y)
    size, guess, truth = cost(m, start), read(m), vy % 26
    name = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    report = dict(train=len(x), test=len(vx), right=share(guess, truth),
                  average_picture=share(average_picture(x, y, vx, vy, 52) % 26, truth),
                  each={name[k]: share(guess[truth == k], truth[truth == k]) for k in range(26)}, cost=size)
    del m
    m = Memory(52, 16).learn(x, y[torch.randperm(len(y), device="cuda")])
    report["shuffled_labels"] = share(read(m), truth)
    (out/"letters.json").write_text(json.dumps(report, indent=1)+"\n")
    print({k: v for k, v in report.items() if k != "each"})


def load_sketches(folder):
    parts = {k: [] for k in ("train", "dev", "test")}
    for i, a in enumerate(ANIMALS):
        m = np.load(Path(folder)/f"{a}.npy", mmap_mode="r", allow_pickle=False)
        r = np.random.default_rng(i).permutation(len(m))
        for k, s in (("test", r[:1000]), ("dev", r[1000:1400]), ("train", r[1400:71400])):
            parts[k].append(np.asarray(m[np.sort(s)]) >= 100)
    get = lambda k: (torch.tensor(np.concatenate(parts[k]).astype(np.uint8)).cuda().reshape(-1, 28, 28),
                     torch.arange(10).repeat_interleave(len(parts[k][0])).cuda())
    return get("train"), get("dev"), get("test")


def overlap(a, x):
    """Shared ink over total ink, for every pair of pictures."""
    a, x = a.reshape(len(a), -1).float(), x.reshape(len(x), -1).float()
    both = a @ x.T
    return both/(a.sum(1)[:, None]+x.sum(1)-both)


def neighbors(a, x, y, k=15):
    """A second opinion that shares nothing with the memory: vote of the most overlapping sketches."""
    best = torch.cat([torch.cat([overlap(b, z).topk(k, 1).values for z in x.split(70000)], 1) for b in a.split(200)])
    tag = torch.arange(best.shape[1], device="cuda")//k
    top = best.topk(k, 1).indices
    return torch.nn.functional.one_hot(tag[top], 10).sum(1).argmax(1)


def sketches(folder, out, animal="rabbit"):
    (x, y), _, (tx, ty) = load_sketches(folder)
    start = time.time()
    m = Memory(10, 100).learn(x, y)
    size = cost(m, start)
    guess = nudged(m, tx, ((0, 0), (0, 1), (1, 0), (0, -1), (-1, 0)))
    guess = guess.argmax(1)
    report = dict(train=len(x), test=len(tx), right=share(guess, ty),
                  average_picture=share(average_picture(x, y, tx, ty, 10), ty),
                  each={a: share(guess[ty == i], ty[ty == i]) for i, a in enumerate(ANIMALS)}, cost=size)
    # Draw every animal, then rate each attempt by how clearly it is read as
    # intended (lead) and how well its ink is explained per dot (fit).
    kinds = torch.arange(10, device="cuda").repeat_interleave(TRIES)
    a = m.draw(kinds, seed=5, firm=1.4)
    g = torch.Generator(device="cuda").manual_seed(5)
    style = torch.multinomial(m.often.reshape(10, 100)[kinds].float(), 1, generator=g)[:, 0]
    e = m.explain(a).reshape(-1, 10, 100).logsumexp(2)
    own = e.gather(1, kinds[:, None])[:, 0]
    lead = own-e.scatter(1, kinds[:, None], -1e9).max(1).values
    ink = a.sum((1, 2))
    fit = own/ink.clamp(min=20)
    rank = lambda v: v.reshape(10, TRIES).argsort(1).argsort(1)
    score = torch.minimum(rank(lead), rank(fit))
    top = score.topk(KEEP).indices
    picked = torch.zeros(10, TRIES, dtype=torch.bool, device="cuda").scatter_(1, top, True)
    second = neighbors(a, x, y) == kinds
    human = neighbors(tx.reshape(10, 1000, 28, 28)[:, :TRIES].reshape(-1, 28, 28), x, y) == kinds
    part = lambda v, i=slice(None): [int(v.reshape(10, TRIES)[i].sum()), v.reshape(10, TRIES)[i].numel()]
    k = ANIMALS.index(animal)
    report["second_opinion"] = {
        name: dict(all_attempts=part(second, i), picked=[int((second.reshape(10, TRIES) & picked)[i].sum()), int(picked[i].sum())],
                   new_human_sketches=part(human, i)) for name, i in (("ten animals", slice(None)), (animal, slice(k, k+1)))}
    pool = x[y == k]
    mine, rows = a[k*TRIES:(k+1)*TRIES], []
    near = overlap(mine, pool).max(1)
    people = overlap(tx[ty == k][:TRIES], pool).max(1).values
    order = {int(t): i+1 for i, t in enumerate(top[k])}
    for i in range(TRIES):
        j = k*TRIES+i
        rows.append(dict(attempt=i+1, style=int(style[j]), ink=int(ink[j]), log_chance=round(own[j].item(), 2),
                         lead=round(lead[j].item(), 2), fit=round(fit[j].item(), 4), score=int(score[k, i]),
                         picked=order.get(i), second_opinion=ANIMALS[int(neighbors(a[j:j+1], x, y)[0])],
                         closest_overlap=round(near.values[i].item(), 3),
                         dots=np.packbits(mine[i].cpu().numpy().astype(np.uint8)).tobytes().hex()))
    q = lambda v: [round(v.median().item(), 3), round(v.max().item(), 3)]
    chosen = picked[k]
    report["closest_overlap_median_max"] = dict(all_attempts=q(near.values), picked=q(near.values[chosen]), new_human_sketches=q(people))
    (out/"sketches.json").write_text(json.dumps(report, indent=1)+"\n")
    (out/f"{animal}-attempts.json").write_text(json.dumps(dict(animal=animal, tries=TRIES, keep=KEEP, attempts=rows), separators=(",", ":"))+"\n")
    print({a: b for a, b in report.items() if a != "each"})
    sheet(mine, order, out/f"{animal}-attempts.png")
    pairs(mine[top[k]], pool[near.indices[top[k]]], near.values[top[k]], out/f"{animal}-closest.png")


def tile(t, size):
    return Image.fromarray(((1-t.cpu().numpy().astype(float))*255).astype(np.uint8)).resize((size, size), Image.NEAREST).convert("RGB")


def sheet(a, order, path, cols=16, size=84):
    im = Image.new("RGB", (cols*92+8, -(-len(a)//cols)*110+8), (250, 249, 245))
    d, font = ImageDraw.Draw(im), ImageFont.load_default(13)
    for i, t in enumerate(a):
        x, y = 8+i % cols*92, 8+i//cols*110
        if i in order:
            d.rectangle((x-4, y-4, x+size+3, y+size+3), fill=(214, 120, 20))
        im.paste(tile(t, size), (x, y))
        d.text((x, y+size+5), f"{i+1}"+(f"  pick {order[i]}" if i in order else ""), fill=(60, 60, 60), font=font)
    im.save(path)


def pairs(a, b, v, path, size=112):
    im = Image.new("RGB", (len(a)*120+70, 2*120+34), (250, 249, 245))
    d, font = ImageDraw.Draw(im), ImageFont.load_default(14)
    d.text((8, 60), "Drawn", fill=(60, 60, 60), font=font)
    d.text((8, 180), "Closest", fill=(60, 60, 60), font=font)
    for i in range(len(a)):
        im.paste(tile(a[i], size), (70+i*120, 8))
        im.paste(tile(b[i], size), (70+i*120, 128))
        d.text((70+i*120, 246), f"overlap {v[i].item():.2f}", fill=(60, 60, 60), font=font)
    im.save(path)


def photos(folder, out):
    from animal_memory import NAMES, Reader, load
    x, y = load(folder, *[f"data_batch_{i}" for i in (1, 2, 3, 4)])
    vx, vy = load(folder, "test_batch")
    x, y = torch.cat([x, x.flip(3)]), torch.cat([y, y])
    start = time.time()
    guess = Reader(x, y).read(vx).argmax(1)
    report = dict(train=len(x)//2, test=len(vx), right=share(guess, vy), seconds=round(time.time()-start, 1),
                  average_picture=share(average_picture(x, y, vx, vy, 6), vy),
                  each={n: share(guess[vy == i], vy[vy == i]) for i, n in enumerate(NAMES)},
                  peak_gpu_gb=round(torch.cuda.max_memory_allocated()/1e9, 1))
    (out/"photos.json").write_text(json.dumps(report, indent=1)+"\n")
    print(report)


if __name__ == "__main__":
    if len(sys.argv) < 4 or sys.argv[1] not in ("letters", "sketches", "photos"):
        sys.exit(__doc__)
    out = Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    globals()[sys.argv[1]](sys.argv[2], out, *sys.argv[4:])
