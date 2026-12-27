"""Read and draw small animal photos by counting visual words. No gradients.

A visual word is a kind of small patch, found by grouping patches that look
alike. Reading counts which words appear where for each animal. Drawing picks
patches by how often they were seen in that place, and beside each other.
"""

import pickle
from pathlib import Path

import numpy as np
import torch

NAMES = ("bird", "cat", "deer", "dog", "frog", "horse")
SIDE, GRID, STEP = 27, 3, 4


def load(folder, *files):
    xs, ys = [], []
    for f in files:
        b = pickle.loads((Path(folder)/f).read_bytes(), encoding="bytes")
        label = np.array(b[b"labels"])
        keep = (label >= 2) & (label <= 7)
        xs.append(b[b"data"][keep]); ys.append(label[keep]-2)
    return torch.tensor(np.concatenate(xs)).cuda().reshape(-1, 3, 32, 32), torch.tensor(np.concatenate(ys)).cuda()


def group(z, k, g, rounds=12, unit=False):
    """Gather similar rows around k running averages."""
    c = z[torch.randperm(len(z), generator=g, device="cuda")[:k]].clone()
    for _ in range(rounds):
        a = nearest(z, c, unit)
        n = torch.zeros_like(c).index_add_(0, a, z)
        many = torch.bincount(a, minlength=k)[:, None]
        c = n/(n.norm(dim=1, keepdim=True)+1e-6) if unit else torch.where(many > 0, n/many.clamp(min=1), c)
    return c


def nearest(z, c, unit=False):
    bias = 0 if unit else (c*c).sum(1)/2
    return torch.cat([(b @ c.T-bias).argmax(1) for b in z.split(40000)])


class Reader:
    def __init__(self, x, y, words=4000, top=3, seed=0):
        g = torch.Generator("cuda").manual_seed(seed)
        self.top, self.k = top, words
        s = torch.cat([self.raw(b).reshape(-1, 108)[torch.randperm(len(b)*SIDE**2, generator=g, device="cuda")[:40000]]
                       for b in x[torch.randperm(len(x), generator=g, device="cuda")[:5000]].split(500)])
        self.mu = s.mean(0)
        e, v = torch.linalg.eigh(torch.cov(s.T))
        self.w = v @ torch.diag((e+.1)**-.5) @ v.T
        self.c = group(self.level(s), words, g, unit=True)
        i = torch.arange(SIDE, device="cuda")*GRID//SIDE
        self.cell = (i[:, None]*GRID+i[None]).reshape(-1)
        n = torch.zeros(6, GRID**2*words, device="cuda")
        for i in range(0, len(x), 512):
            n.index_add_(0, y[i:i+512], self.has(x[i:i+512]))
        p = (n+1)/(torch.bincount(y).float()[:, None]+2)
        self.yes, self.no = p.log(), (1-p).log()

    def raw(self, x):
        u = torch.nn.functional.unfold(x.float(), 6).transpose(1, 2)
        u = u-u.mean(2, True)
        return u/(u.var(2, keepdim=True)+10).sqrt()

    def level(self, u):
        z = (u-self.mu) @ self.w
        return z/z.norm(dim=-1, keepdim=True)

    def has(self, x):
        """Which words appear in which ninth of each picture."""
        t = (self.level(self.raw(x)) @ self.c.T).topk(self.top, 2).indices+self.cell[None, :, None]*self.k
        return torch.zeros(len(x), GRID**2*self.k, device="cuda").scatter_(1, t.reshape(len(x), -1), 1.)

    def read(self, x):
        return torch.cat([(lambda h: h @ self.yes.T+(1-h) @ self.no.T)(self.has(b)) for b in x.split(512)])


class Painter:
    """Patches of 8 by 8 dots placed every 4, so neighbors overlap and blend."""
    def __init__(self, x, y, tiles=1024, styles=40, seed=0):
        g = torch.Generator("cuda").manual_seed(seed)
        self.tiles, self.styles = tiles, styles
        p = self.cut(x)
        n, self.m, d = p.shape
        self.side = int(self.m**.5)
        flat = p.reshape(-1, d)
        self.c = group(flat[torch.randperm(len(flat), generator=g, device="cuda")[:200000]], tiles, g)
        code = nearest(flat, self.c).reshape(n, self.side, self.side)
        small = torch.nn.functional.avg_pool2d(x.float(), 4).reshape(n, -1)
        style = torch.empty(n, dtype=torch.long, device="cuda")
        for k in range(6):
            r = (y == k).nonzero()[:, 0]
            style[r] = nearest(small[r], group(small[r], styles, g, 20))
        unit = y*styles+style
        self.often = torch.bincount(unit, minlength=6*styles).reshape(6, styles).float()
        def count(a, b, na, nb):
            return torch.bincount((a*nb+b).reshape(-1), minlength=na*nb).reshape(na, nb).float()
        place = torch.arange(self.m, device="cuda").reshape(1, self.side, self.side)
        every = count(torch.zeros_like(code), code, 1, tiles)[0]
        base = (every+1)/(every.sum()+tiles)
        kind = count(y[:, None, None]*self.m+place, code, 6*self.m, tiles)
        kind = (kind+50*base)/(kind.sum(1, keepdim=True)+50)
        here = count(unit[:, None, None]*self.m+place, code, 6*styles*self.m, tiles)
        self.here = ((here+15*kind.reshape(6, 1, self.m, tiles).expand(6, styles, self.m, tiles).reshape(-1, tiles))
                     / (here.sum(1, keepdim=True)+15)).log()
        across, down = count(code[:, :, :-1], code[:, :, 1:], tiles, tiles), count(code[:, :-1], code[:, 1:], tiles, tiles)
        tie = lambda t: ((t+30*base)/(t.sum(1, keepdim=True)+30)).log()-base.log()
        self.across, self.down = tie(across), tie(down)

    def cut(self, x):
        return torch.nn.functional.unfold(x.float(), 8, stride=STEP).transpose(1, 2)

    def draw(self, kinds, seed=0, sweeps=12, join=.6):
        g = torch.Generator("cuda").manual_seed(seed)
        kinds = torch.as_tensor(kinds, device="cuda")
        unit = kinds*self.styles+torch.multinomial(self.often[kinds], 1, generator=g)[:, 0]
        n, s = len(kinds), self.side
        local = self.here.reshape(-1, self.m, self.tiles)[unit].reshape(n, s, s, self.tiles)
        pick = lambda l: torch.multinomial(l.softmax(-1).reshape(-1, self.tiles), 1, generator=g).reshape(l.shape[:-1])
        code = pick(local)
        for t in range(sweeps):
            firm = .8+1.2*t/sweeps
            for r in range(s):
                for c in range(s):
                    l = local[:, r, c].clone()
                    if c: l += join*self.across[code[:, r, c-1]]
                    if c < s-1: l += join*self.across.T[code[:, r, c+1]]
                    if r: l += join*self.down[code[:, r-1, c]]
                    if r < s-1: l += join*self.down.T[code[:, r+1, c]]
                    code[:, r, c] = pick(l*firm)
        ramp = torch.tensor([1, 2, 3, 4, 4, 3, 2, 1.], device="cuda")
        w = (ramp[:, None]*ramp).reshape(1, 1, -1).repeat(1, 1, 3)
        fold = lambda t: torch.nn.functional.fold(t.transpose(1, 2), 32, 8, stride=STEP)
        return (fold(self.c[code.reshape(n, -1)]*w)/fold(w.expand(n, self.m, -1).clone())).clamp(0, 255)
