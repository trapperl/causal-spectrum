"""Shared JEPA worker for the matched reference and the full 173 learner."""
import copy
import numpy as np
import torch
from torch.nn import functional as F

if __package__:
    from . import data, memory, net, objective
else:
    import data, memory, net, objective

SEED = 173
TRAIN = 1200
COUNT = 1600
WARM = 128
PER_GROUP = 32
STEPS = 4800
MODES = ('full', 'no_memory', 'no_children', 'no_caption', 'no_image', 'no_sound', 'degraded')


def scheduled(records, first, h, epoch=0, large=False):
    """Exactly 24 windows per source at each delay, in eight mixed batches."""
    if len(records) != 8 or first % 8 or h not in data.HORIZONS:
        raise ValueError('invalid training group')
    rng = np.random.default_rng([SEED, first, h, epoch])
    parts = []
    for record in records:
        size = len(record[0])-15-h
        if size < 24:
            raise ValueError('insufficient training frames')
        starts = rng.choice(size, size=24, replace=False)
        parts.append(data.windows(record, starts, np.full(24, h)))
    stride = 24 if large else 3
    for j in range(0, 24, stride):
        yield tuple(np.concatenate([v[j:j+stride] for v in column]) for column in zip(*parts))


def cpu(x):
    if torch.is_tensor(x):
        return x.detach().cpu()
    if isinstance(x, dict):
        return {k: cpu(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(cpu(v) for v in x)
    if isinstance(x, np.generic):
        return x.item()
    return x


def array(tensor):
    return tensor.detach().float().cpu().numpy()


def evidence_batch(parts):
    # Stack each kind independently. A caption with no eligible text
    # contributes zero targets to the caption graph, never a zero label.
    xx, yy, sources, present = zip(*parts)
    combine = lambda seq: tuple(np.concatenate(items) for items in zip(*seq))
    return combine(xx), combine(yy), np.concatenate(sources), np.concatenate(present)


class Arm:
    def __init__(self, enhanced, library, device, *, factory=net.JEPA):
        self.device = torch.device(device)
        self.enhanced = bool(enhanced)
        self.library = library
        torch.manual_seed(SEED)
        self.model = factory().to(self.device)
        self.optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=3e-4, weight_decay=.01, foreach=False)
        self.balance = objective.Balance()
        self.anchor = self.probes = self.graph = None
        self.step = 0
        self.paired = False
        self.reads = dict(history=0, memory=0, recursive=0, ordered_revisits=0)
        self.losses = dict(base=0., combined=0.)
        self.checks = {}

    def tensors(self, batch):
        return tuple(torch.as_tensor(v, device=self.device) for v in batch)

    def correct(self, pred, past, h, mode, available=None):
        """A continuation can attach trained readouts to supported roles."""
        return pred

    def record_error(self, pred, target, have):
        """173 does not need a pass-local residual sample."""

    def new_memory(self, state):
        return memory.Memory(self.library)

    @torch.no_grad()
    def calibrate(self, tape):
        """Copy only the measuring instrument. The EMA keeps learning."""
        if not self.enhanced or self.step != PER_GROUP * WARM // 8 or self.anchor is not None:
            raise ValueError('wrong calibration boundary')
        self.anchor = copy.deepcopy(self.model.target).eval().requires_grad_(False)
        samples = []
        for a in range(0, WARM, 16):
            parts = [data.windows(tape.read(j), np.array([0]), np.array([1]))
                     for j in range(a, a+16)]
            args = self.tensors(tuple(np.concatenate(x) for x in zip(*parts)))
            x, s, t = args[:3]
            samples.append(array(self.anchor.packets(x[:, -1], s[:, -1], t)))
        self.probes = memory.Probes(np.concatenate(samples))
        self.graph = memory.Memory(self.library)

    @torch.no_grad()
    def evidence(self, x, s, t, h, mode, training):
        if self.graph is None:
            return None, None
        # This function cannot see the future packet. Explicitly withhold
        # text from the T scope, including the text-presence indicator.
        which = (0, 5, 10, 15)
        i, a = self.anchor.av(x[:, which].flatten(0, 1), s[:, which].flatten(0, 1))
        c = self.anchor.text(t)
        binary = self.probes.history(array(i).reshape(len(x), 4, -1),
                                     array(a).reshape(len(x), 4, -1),
                                     array(c), t.ne(0).any(1).cpu().numpy())
        evidence = self.graph.read(h, binary, mode, training=training)
        return binary, evidence

    def update(self, batch, first, h, collect=True):
        x, s, t, horizon, y, a = self.tensors(batch)
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        past, ev = self.evidence(x, s, t, h, 'full', True)
        m = objective.memory_tensor(ev, x.device, len(x))
        # Autocast only the online forward. EMA, probes, spectral operations
        # and loss reductions remain FP32. BF16 needs no gradient scaler.
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16,
                            enabled=x.device.type == 'cuda'):
            pred, aux = self.model(x, s, t, horizon, m, return_aux=True)
        have = t.ne(0).any(1)
        pred = self.correct(pred, past, h, 'full', have)
        with torch.no_grad():
            target = self.model.target.packets(y, a, t)
            if collect and self.enhanced:
                self.record_error(pred, target, have)
        # Only the loss sees the future packet, after prediction and
        # correction. Models before 183 ignore the optional fixed targets.
        if hasattr(self.model, 'forecast_signal'):
            aux['signal'] = x[:, -1], s[:, -1], y, a
        base = self.model.loss(pred, target, have, aux)
        total = base
        if self.enhanced:
            terms = objective.losses(self.model, aux, target, have, ev)
            total = self.balance.combine(self.model, base, terms, self.step+1)
        if not torch.isfinite(total).item():
            raise ValueError('nonfinite training loss')
        total.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1., error_if_nonfinite=True)
        self.optimizer.step()
        self.model.update_ema(.996)
        self.losses['combined'] += total.detach().item()
        self.losses['base'] += base.detach().item()
        self.step += 1
        if ev is not None:
            for k, e in enumerate(ev):
                eligible = have.cpu().numpy() if k else np.ones(len(x), bool)
                n = int(eligible.sum())
                self.reads['history'] += n
                self.reads['memory'] += int((e['law'][eligible].sum(1) > 0).sum())
                self.reads['recursive'] += int((e['depth'][eligible] >= 2).sum())
                self.reads['ordered_revisits'] += min(int((e['priority'][eligible] > 1e-9).sum()),
                                                      max(1, n//4))
            if not collect:
                return None
            with torch.no_grad():
                future = self.probes.outcomes(array(self.anchor.packets(y, a, t)))
            return past, future, np.repeat(np.arange(first, first+8, dtype=np.int64), len(x)//8), have.cpu().numpy()

    def group(self, records, first, tape, check=lambda: None):
        if first * PER_GROUP != self.step * 8 or len(records) != 8:
            raise ValueError('mismatched training cursor')
        pending = {}
        for h in data.HORIZONS:
            history = []
            for batch in scheduled(records, first, h):
                evidence = self.update(batch, first, h)
                if evidence is not None:
                    history.append(evidence)
            if history:
                pending[h] = evidence_batch(history)
            check()
        if self.graph is not None:
            self.graph.observe(pending, first+8)
        if self.enhanced and first+8 == WARM:
            self.calibrate(tape)
        check()

    @torch.no_grad()
    def forecast(self, visible, mode='full'):
        """Query a loaded model with no candidate or hidden data."""
        x, s, t, horizon = self.tensors(visible)
        if mode not in MODES or not 0 < len(x) <= 24:
            raise ValueError('invalid query')
        h = int(horizon[0].item())
        if h not in data.HORIZONS or not (horizon == h).all().item():
            raise ValueError('mixed or unsupported delay')
        self.model.eval()
        if mode == 'no_caption':
            t = torch.zeros_like(t)
        if mode == 'no_image':
            x = torch.zeros_like(x)
        if mode == 'no_sound':
            s = torch.zeros_like(s)
        if mode == 'degraded':
            # Fixed contrast and attenuation with rounding to the input grids.
            x = (x*32).round()/128
            s = (s*8192).round()/32768
        past, ev = self.evidence(x, s, t, h, mode, False)
        m = objective.memory_tensor(ev, x.device, len(x))
        pred = self.model(x, s, t, horizon, m)
        pred = self.correct(pred, past, h, mode)
        depth = ev[0]['depth'] if ev else np.zeros(len(x), np.int64)
        return array(pred), np.stack((depth, depth), 1)

    @torch.no_grad()
    def predict(self, batch, mode):
        pred, depth = self.forecast(batch[:4], mode)
        x, s, t, h, y, a = self.tensors(batch)
        target = array(self.model.target.packets(y, a, t))
        carry = array(self.model.target.packets(x[:, -1], s[:, -1], t)[:, :2])
        novel = np.zeros((len(x), 2), dtype=bool)
        if self.graph is not None:
            joint, _ = self.probes.outcomes(array(self.anchor.packets(y, a, t)))
            is_new = self.graph.pair(int(h[0].item()))[0].novel(joint)
            novel[:] = is_new[:, None]
        return dict(pred=pred, target=target, carry=carry, novel=novel, depth=depth)

    def gap(self, just_seen, later, cursor):
        """Compare an exposed group and the next untrained group at a fixed boundary."""
        def costs(records, first):
            batch = next(scheduled(records, first, 8))
            out = self.predict(batch, 'full')
            p, y = [torch.from_numpy(out[k]) for k in ('pred', 'target')]
            cost = 1-F.cosine_similarity(p, y, dim=-1)
            available = np.any(batch[2] != 0, axis=1)
            return [float(cost[:, 0].mean()), float(cost[:, 1].mean()),
                    float(cost[available, 2].mean()) if available.any() else None]
        self.checks[str(cursor)] = dict(previous=costs(just_seen, cursor-8), before=costs(later, cursor))

    def stats(self):
        return dict(enhanced=self.enhanced, updates=self.step, checks=self.checks,
                    base_and_combined_sums=self.losses, reads=self.reads,
                    gradient=self.balance.state_dict(), graph=self.graph.stats() if self.graph else None)

    def state_dict(self):
        anchor = self.anchor.state_dict() if self.anchor is not None else None
        return cpu(dict(net=self.model.state_dict(), optimizer=self.optimizer.state_dict(), paired=self.paired,
                        anchor=anchor, probes=self.probes.state_dict() if self.probes else None,
                        graph=self.graph.state_dict() if self.graph else None, stats=self.stats()))

    def load_state_dict(self, state):
        stats = state['stats']
        self.step = stats['updates']
        self.paired = state.get('paired', False)
        if (stats['enhanced'] != self.enhanced or self.step % (4 if self.paired else PER_GROUP) or
                not 0 <= self.step <= (1 << 30 if self.paired else STEPS) or (self.enhanced and self.step >= 512) !=
                (state['graph'] is not None)):
            raise ValueError('unexpected training state')
        self.model.load_state_dict(state['net'], strict=True)
        self.optimizer.load_state_dict(state['optimizer'])
        self.balance.load_state_dict(stats['gradient'])
        self.reads, self.losses, self.checks = stats['reads'], stats['base_and_combined_sums'], stats['checks']
        if state['graph'] is not None:
            self.anchor = copy.deepcopy(self.model.target).eval().requires_grad_(False)
            self.anchor.load_state_dict(state['anchor'], strict=True)
            self.probes = memory.Probes.restore(state['probes'])
            self.graph = self.new_memory(state)
            self.graph.load_state_dict(state['graph'])
            if ((not self.paired and self.graph.end*PER_GROUP != self.step*8) or
                    (self.paired and not WARM <= self.graph.end <= COUNT)):
                raise ValueError('inconsistent memory cursor')
