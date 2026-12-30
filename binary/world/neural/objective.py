"""The 173 mathematical training signals and their measured encoder gradients."""
import math
import numpy as np
import torch
from torch.nn import functional as F

if __package__:
    from .memory import BITS
else:
    from memory import BITS

NAMES = ('spectral', 'swap', 'counterexample', 'memory', 'composition')


def incidence(target):
    # Continuous complementary responses give every example equal total
    # mass. All input columns are observed future features, never raw IDs.
    a = torch.sigmoid(target.detach().float())
    return torch.cat((a, 1-a), dim=-1)


def kernel(m):
    # Symmetric conjugate of W with its global constant direction removed.
    r = m.sum(-1)
    b = m * r.clamp_min(1e-12).rsqrt()[:, None] * m.sum(0).clamp_min(1e-12).rsqrt()
    v = r.sqrt() / r.sum().clamp_min(1e-12).sqrt()
    return b @ b.T - v[:, None]*v


def spectral(context, observed):
    if len(context) < 2:
        return None
    z = F.normalize(context.float(), dim=-1)
    z = z - z.mean(0, keepdim=True)
    gram = z @ z.T
    k = kernel(incidence(observed))
    if k.norm().item() < 1e-6:
        return None
    return 1 - (gram*k).sum() / (gram.norm().clamp_min(1e-7)*k.norm())


def memory_tensor(evidence, device, batch):
    if evidence is None:
        return torch.zeros(batch, 3, 256, device=device)
    a, b = evidence
    return torch.as_tensor(np.stack((a['law'], a['law'], b['law']), 1),
                           dtype=torch.float32, device=device)


def losses(model, aux, target, have_text, evidence):
    """Evaluate only within a sensor question and the same horizon.

    The image and sound views share a joint-outcome question. The language
    question has separate contexts built without any visible caption.
    """
    contexts = aux['context'].float()
    present = have_text.bool()
    use = torch.ones_like(present)
    result = {name: [] for name in NAMES}
    bits = torch.as_tensor(BITS, device=contexts.device, dtype=torch.float32)
    for kind, mask in enumerate((use, present)):
        if not mask.any().item():
            continue
        visual = kind == 0
        x = contexts[mask, :2].mean(1) if visual else contexts[mask, 2]
        y = target[mask, :2].flatten(1) if visual else target[mask, 2]
        alignment = spectral(x, y)
        if alignment is not None:
            result['spectral'].append(alignment)
        if evidence is None:
            continue
        data = evidence[kind]

        def take(key, pairs=False):
            v = torch.as_tensor(data[key], device=x.device, dtype=torch.float32)
            return v[mask][:, mask] if pairs else v[mask]

        # Predict responses from the visible neural state BEFORE it receives
        # the memory distribution. Neither branch receives its own label.
        logq = model.readout(x).float().log_softmax(-1)
        p = logq.exp() @ bits
        delta = p[:, None] - p
        same = take('same', True)
        if same.any().item():
            result['swap'].append((same * delta.square()).sum()/same.sum())
        gap = take('different', True)
        support = gap.ne(0)
        if support.any().item():
            margin = (0.5*gap.abs() - gap.sign()*delta).relu()
            result['counterexample'].append(margin[support].square().mean())
        law = take('law')
        supported = law.sum(-1) > 0
        if supported.any().item():
            # Disagreement between ordered views selects the first rows
            # to revisit. Give one extra vote to the most uncertain quartile
            # with positive disagreement. No extra samples or gradient steps.
            priority = take('priority').detach()
            revisit = torch.zeros_like(priority)
            top = priority.topk(max(1, len(priority)//4)).indices
            revisit[top] = (priority[top] > 1e-9).float()
            weight = (1 + revisit)*supported.float()
            result['memory'].append(-(law*logq).sum(-1).dot(weight) / weight.sum())
        block = take('mask') > 0
        if block.any().item():
            result['composition'].append((p - take('compose'))[block].square().mean())
    return {k: torch.stack(v).mean() for k, v in result.items() if v}


def vector(loss, params):
    values = torch.autograd.grad(loss, params, allow_unused=True, retain_graph=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g).detach().float().flatten()
                      for p, g in zip(params, values)])


class Balance:
    """Freeze one coefficient per term at its first usable gradient.

    Measurements are made before clipping, on the same forward pass,
    with the same masks. A measurement never writes to parameter .grad.
    """
    def __init__(self):
        self.terms = {k: dict(n=0, total=0., weight=None, checks=0,
                              norm_sum=0., cosine_sum=0.) for k in NAMES}
        self.joint = dict(checks=0, last=None, max_relative_delta=0.)

    def combine(self, model, base, terms, step):
        params = tuple(model.online.parameters())
        checking = (step % 128 == 0 or
                    any(self.terms[k]['weight'] is None for k in terms))
        answer = base
        if checking:
            g0 = vector(base, params)
            n0 = g0.norm().item()
            if not math.isfinite(n0):
                raise ValueError('nonfinite base gradient')
            change = torch.zeros_like(g0)
        for k, loss in terms.items():
            measure = self.terms[k]
            val = loss.detach().item()
            if not math.isfinite(val):
                raise ValueError('nonfinite mathematical objective')
            measure['total'] += val
            measure['n'] += 1
            if checking:
                g = vector(loss, params)
                norm = g.norm().item()
                if not math.isfinite(norm):
                    raise ValueError('nonfinite mathematical gradient')
                if min(n0, norm) > 1e-8:
                    cosine = g.dot(g0).item()/(n0*norm)
                    if measure['weight'] is None:
                        measure.update(weight=.25*n0/norm, step=step, first_norm=norm,
                                       base_norm=n0, first_cosine=cosine)
                    measure['norm_sum'] += norm
                    measure['cosine_sum'] += cosine
                    measure['checks'] += 1
                if measure['weight'] is not None:
                    change.add_(g, alpha=measure['weight'])
            if measure['weight'] is not None:
                answer = answer + loss*measure['weight']
        if checking and n0 > 1e-8:
            relative = change.norm().item()/n0
            self.joint['checks'] += 1
            self.joint['last'] = relative
            self.joint['max_relative_delta'] = max(relative, self.joint['max_relative_delta'])
        return answer

    def state_dict(self):
        return dict(terms=self.terms, joint=self.joint)

    def load_state_dict(self, state):
        if set(state['terms']) != set(NAMES):
            raise ValueError('loss registry changed')
        self.terms, self.joint = state['terms'], state['joint']
