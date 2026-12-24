"""Use the two learned-map extensions after a frozen calibration.

Inputs are the existing observations and the frozen safe point map with its
uncertainty flags. No simulator variables, test families or seeds are needed.
"""
from dataclasses import dataclass

import numpy as np

import bridge127
import probe125
import schedule127


@dataclass(frozen=True)
class Inquiry:
    method: str
    panels: tuple
    evidence: object
    proof: dict

    def resolve(self, baseline, pending, observe):
        """Ask exactly the locked questions. Return routes, open links and details."""
        n = schedule127.N**2
        if baseline.shape != (2, n) or pending.shape not in ((n,), (2, n)):
            raise ValueError('Expected two route tables and site or link uncertainty')
        if not self.panels:
            return baseline.copy(), np.broadcast_to(pending, baseline.shape).copy(), {}
        answers = [observe(b, x).copy() for b, x in self.panels]
        if self.method == 'witness125':
            return probe125.decode(self.evidence, self.panels, answers, baseline, link_mask=True)
        return bridge127.decode(self.evidence, self.panels, answers, baseline)


def prepare(graph, views, offsets, pins):
    """Preserve an existing witness first, otherwise try to create one."""
    prior = probe125.prepare(graph, views, offsets, pins)
    if prior.panels:
        return Inquiry('witness125', prior.panels, prior, prior.info)
    if prior.info['count'] == 2:
        q = bridge127.inspect(graph, views, offsets, pins)
        if q is not None:
            panels, proof = schedule127.design(q)
            return Inquiry('anchor127', panels, q, dict(calibration=q.info, **proof))
    return Inquiry('unchanged', (), None, prior.info)
