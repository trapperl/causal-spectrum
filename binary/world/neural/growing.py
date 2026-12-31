"""A 174 enhanced JEPA. One trainable vector per supported error contrast."""
import numpy as np
import torch
from torch.nn import functional as F

if __package__:
    from . import learner, memory, regrow, roles
    from .contrast174 import contrast
    from .guard import MIB, check
else:
    import learner, memory, regrow, roles
    from contrast174 import contrast
    from guard import MIB, check


SCOPE_BYTES = 4*MIB
READOUT_BYTES = 32*MIB
# 128 FP32 coordinates plus gradient, two moments, optimizer scalar, save
# copies, Python objects and stacking workspace. Guard also checks real peaks.
CHARGE = 16*1024
D = 128


def name(index, role, channel):
    return f'c_{index}_{role.key}_{role.generation}_{channel}'


def channels(index):
    return (2,) if index % 2 else (0, 1)


def eligible(graph):
    return {name(s.index, r, k) for s in graph.scopes for r in s.graph.live
            for k in channels(s.index)}


class GrowingArm(learner.Arm):
    readout_bytes = READOUT_BYTES

    def __init__(self, library, device, *, factory=learner.net.JEPA):
        super().__init__(True, library, device, factory=factory)
        self.model.corrections = torch.nn.ParameterDict()
        self.centers = {}
        self.last_error = None
        self.reads.update(compound_reads_174=0, child_of_174_reads=0, correction_reads=0)

    def new_memory(self, state):
        graph = memory.Memory(self.library)
        if 'epoch' in state['graph']['tables'][0]['graph']:
            regrow.install(graph, SCOPE_BYTES)
        return graph

    def _add(self, key, center):
        check(key not in self.centers and type(center) is float and 0 < center < 1 and
              (len(self.centers)+1)*CHARGE <= self.readout_bytes)
        p = torch.nn.Parameter(torch.zeros(D, device=self.device))
        self.model.corrections[key] = p
        self.centers[key] = center
        # Append in the same order on restore. AdamW creates moments and a
        # step counter on the first gradient, never borrowing a parent's age.
        self.optimizer.param_groups[0]['params'].append(p)

    def _retire(self, keep):
        params = self.optimizer.param_groups[0]['params']
        dead = set(self.centers) - keep
        for key in dead:
            p = self.model.corrections[key]
            self.optimizer.state.pop(p, None)
            del self.model.corrections[key], self.centers[key]
        if dead:
            registered = {id(p) for p in self.model.parameters() if p.requires_grad}
            params[:] = [p for p in params if id(p) in registered]
            check(len(params) == len(registered))
        return len(dead)

    def state_dict(self):
        result = super().state_dict()
        result['corrections'] = list(self.centers.items())
        return result

    def load_state_dict(self, state):
        check(not self.centers and len(state['optimizer']['param_groups']) == 1)
        for key, center in state.get('corrections', []):
            self._add(key, center)
        super().load_state_dict(state)
        check(self.paired and self.graph is not None and set(self.centers) <= eligible(self.graph))
        for field in ('compound_reads_174', 'child_of_174_reads', 'correction_reads'):
            self.reads.setdefault(field, 0)

    def correct(self, pred, past, h, mode, available=None):
        if past is None or mode == 'no_memory':
            return pred
        training = available is not None
        columns = list(pred.unbind(1))
        for scope, x in zip(self.graph.pair(h), past):
            live = [r for r in scope.graph.live if mode != 'no_children' or r.depth == 1]
            if not live:
                continue
            z, valid = roles.traced_expand(x, live)
            allowed = (available.cpu().numpy() if training and scope.index % 2
                       else np.ones(len(x), bool))
            if training:
                fresh = {r.key for r in live if r.generation >= regrow.GEN}
                for r in live:
                    if r.key in fresh and r.depth >= 2:
                        used = int((valid[r.key] & allowed).sum())
                        self.reads['compound_reads_174'] += used
                        if fresh.intersection(r.fields):
                            self.reads['child_of_174_reads'] += used
            for k in channels(scope.index):
                bits, params = [], []
                for r in live:
                    key = name(scope.index, r, k)
                    if key not in self.centers:
                        continue
                    known = valid[r.key] & allowed
                    if not known.any():
                        continue
                    if training:
                        self.reads['correction_reads'] += int(known.sum())
                    bits.append(np.where(known, z[:, r.key]-self.centers[key], 0.))
                    params.append(self.model.corrections[key])
                if params:
                    design = torch.as_tensor(np.stack(bits, 1), dtype=torch.float32,
                                             device=self.device)
                    columns[k] = columns[k].float() + design @ torch.stack(params)
        return torch.stack(columns, 1)

    def record_error(self, pred, target, have):
        delta = F.normalize(target.float(), dim=-1) - F.normalize(pred.float(), dim=-1)
        delta[~have, 2] = 0
        self.last_error = delta.detach().to(device='cpu', dtype=torch.float16)

    def publish(self, bank, errors, resources=lambda: None):
        """Install one complete census, after all paired steps for this epoch."""
        graph, stats = bank.publish(self.graph, self.library, SCOPE_BYTES, resources)
        retired = self._retire(eligible(graph))
        offers, tested = [], 0
        for scope in graph.scopes:
            if not scope.graph.live:
                continue
            x, _, src = bank.rows(scope.index)
            fold = regrow.fold(src, bank.epoch, scope.graph.seed)
            z, valid = roles.traced_expand(x, scope.graph.live)
            for k in channels(scope.index):
                # All caption windows for a recording have the same availability.
                e = errors[np.unique(src), scope.index//2, :, k].reshape(-1, D)
                e = np.ascontiguousarray(e, np.float64)
                check(len(e) == len(src) and np.isfinite(e).all())
                for r in scope.graph.live:
                    key = name(scope.index, r, k)
                    if key in self.centers:
                        continue
                    tested += 1
                    result = contrast(z[:, r.key], valid[r.key], src, fold, e)
                    if result is not None:
                        gain, center = result
                        offers.append((-gain, key, center))
                resources()
        room = self.readout_bytes//CHARGE - len(self.centers)
        for _, key, center in sorted(offers)[:room]:
            self._add(key, center)
        self.graph = graph
        resources()
        summary = {k: int(sum(row[k] for row in stats)) for k in stats[0] if k != 'depth'}
        summary.update(depth=max(row['depth'] for row in stats), noise=graph.noise.stats(),
                       tested_vectors=tested, retired_vectors=retired,
                       added_vectors=min(room, len(offers)), unfunded_vectors=max(0, len(offers)-room),
                       live_vectors=len(self.centers), vector_bytes=CHARGE*len(self.centers),
                       trainable_parameters=sum(p.numel() for p in self.model.parameters()
                                                if p.requires_grad))
        return summary
