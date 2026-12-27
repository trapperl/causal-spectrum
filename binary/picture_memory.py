"""One memory of counts that both reads and draws small black and white pictures.

For every kind of picture, count how often each dot is inked given the dots
already drawn beside it. Reading asks which kind makes a picture least
surprising. Drawing runs the same counts forward, one dot at a time.
No gradients: training is sorting pictures into styles and adding ones.
"""

import torch

NEAR = ((0, -1), (-1, 0), (-1, -1), (-1, 1), (0, -2), (-2, 0), (-1, 2), (-1, -2), (0, -3), (-2, 1))
LEVELS = (0, 2, 4, 7, 10)


def contexts(x):
    """Pack the ink of the nearby, already drawn dots. x is pictures by height by width, 0 or 1."""
    n, h, w = x.shape
    pad = torch.zeros(n, h+3, w+6, dtype=torch.int32, device=x.device)
    pad[:, 3:, 3:-3] = x
    code = torch.zeros(n, h, w, dtype=torch.int32, device=x.device)
    for bit, (dy, dx) in enumerate(NEAR):
        code += pad[:, 3+dy:3+dy+h, 3+dx:3+dx+w] << bit
    return code


class Memory:
    def __init__(self, kinds, styles, size=28, trust=(1, 4, 4, 6, 8), device="cuda"):
        self.kinds, self.styles, self.size, self.trust, self.device = kinds, styles, size, trust, device

    def sort_styles(self, x, y, rounds=12, seed=0):
        """Group each kind into styles by plain dot counts, reassigning until settled."""
        g = torch.Generator(device=self.device).manual_seed(seed)
        flat, out = x.reshape(len(x), -1).float(), torch.empty(len(x), dtype=torch.long, device=self.device)
        for k in range(self.kinds):
            rows = (y == k).nonzero()[:, 0]
            z = flat[rows]
            s = torch.randint(self.styles, (len(rows),), generator=g, device=self.device)
            centers = z[torch.randperm(len(z), generator=g, device=self.device)[:self.styles]]*.8+.1
            for _ in range(rounds):
                s = (z @ torch.log(centers).T + (1-z) @ torch.log(1-centers).T).argmax(1)
                one = torch.nn.functional.one_hot(s, self.styles).float()
                centers = (one.T @ z + .5)/(one.sum(0)[:, None]+1)
            out[rows] = s
        return out

    def learn(self, x, y):
        self.style = self.sort_styles(x, y)
        unit, d = y*self.styles+self.style, self.size**2
        self.units = self.kinds*self.styles
        self.often = torch.bincount(unit, minlength=self.units)
        code, ink = contexts(x).reshape(len(x), d), x.reshape(len(x), d).bool()
        place = torch.arange(d, device=self.device)
        self.all, self.ink = [], []
        for bits in LEVELS:
            seen = torch.zeros(self.units*d << bits, dtype=torch.int32, device=self.device)
            inked = torch.zeros_like(seen)
            for i in range(0, len(x), 8192):
                at = (((unit[i:i+8192, None]*d+place) << bits) + (code[i:i+8192] & ((1 << bits)-1))).reshape(-1)
                seen.index_add_(0, at, torch.ones_like(at, dtype=torch.int32))
                inked.index_add_(0, at, ink[i:i+8192].reshape(-1).int())
            self.all.append(seen); self.ink.append(inked)
        return self

    def chance(self, unit, place, code):
        """Chance of ink, trusting longer contexts more as they collect more counts."""
        p = torch.full(torch.broadcast_shapes(unit.shape, place.shape, code.shape), .2, device=self.device)
        base = unit*self.size**2+place
        for bits, trust, seen, inked in zip(LEVELS, self.trust, self.all, self.ink):
            at = (base << bits) + (code & ((1 << bits)-1))
            p = (inked[at]+trust*p)/(seen[at]+trust)
        return p.clamp(.002, .998)

    def explain(self, x):
        """How well each kind and style explains each picture."""
        d = self.size**2
        code, ink = contexts(x).reshape(len(x), d), x.reshape(len(x), d).bool()
        out, place = torch.empty(len(x), self.units, device=self.device), torch.arange(d, device=self.device)
        for u in range(self.units):
            p = self.chance(torch.tensor(u, device=self.device), place, code)
            out[:, u] = torch.where(ink, p, 1-p).log().sum(1)
        return out + torch.log((self.often+1.)/(self.often.sum()+self.units))

    def read(self, x, batch=2048):
        return torch.cat([self.explain(b).reshape(len(b), self.kinds, self.styles).logsumexp(2) for b in x.split(batch)])

    def draw(self, kinds, seed=0, firm=1.):
        """Draw one picture per requested kind. firm above 1 makes each choice more decided."""
        g = torch.Generator(device=self.device).manual_seed(seed)
        kinds = torch.as_tensor(kinds, device=self.device)
        often = self.often.reshape(self.kinds, self.styles)[kinds].float()
        unit = kinds*self.styles+torch.multinomial(often, 1, generator=g)[:, 0]
        n, s = len(kinds), self.size
        pad = torch.zeros(n, s+3, s+6, dtype=torch.int32, device=self.device)
        for r in range(s):
            for c in range(s):
                code = sum(pad[:, 3+r+dy, 3+c+dx] << b for b, (dy, dx) in enumerate(NEAR))
                p = self.chance(unit, torch.tensor(r*s+c, device=self.device), code)
                p = torch.sigmoid(torch.logit(p)*firm)
                pad[:, 3+r, 3+c] = torch.rand(n, generator=g, device=self.device) < p
        return pad[:, 3:, 3:-3]
