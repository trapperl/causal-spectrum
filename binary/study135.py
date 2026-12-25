"""135. Compare completions of the same paid observation on each world."""
from hashlib import sha256

import numpy as np

import adapt134
import bridge131
import except135 as rule
import motion129 as motion
import read130
import spread133
import study130
import world135 as world


def observe(e, proxies, table, reference=False):
    known, positive = study130.calibration(e)
    if reference:
        import study134
        cmds, panels = study134.choose(known, positive, table, proxies, reference=True)[:2]
        cmd, panel = cmds[:, 2], panels[:, 2]
    else:
        cmd, panel = adapt134.plan(known, positive, table, 'adaptive', proxies)
    lines = np.where(cmd[:, None, None], panel.swapaxes(-1, -2), panel)
    if not read130.legal(lines).all() or (lines.sum(-1) != 6).any():
        raise ValueError('Illegal placement')
    reply = motion.step_np(panel, e.labels, cmd)
    added, obs = study130.observe(panel, reply, cmd)
    if ((added & known).any() or (added.sum((1, 2, 3)) != 144).any()
            or not np.array_equal(obs, added & e.labels)):
        raise ValueError('Observation budget or readout failed')
    return known, positive, cmd, panel, reply, known | added, positive | obs


def evaluate(e, proxies, mask, table, reference=False):
    before, signs, cmd, panel, reply, k, x = observe(e, proxies, table, reference)
    if reference:
        import reference135
        maps, evidence = rule.complete(k, x, table, reference135.vote, reference135.geometry,
                                        reference135.vicinity)
        scores = spread133.measure_reference(e, maps)
    else:
        maps, evidence = rule.complete(k, x, table)
        scores = spread133.measure(e, maps)

    # Scorer-only diagnostics start here. A witness has both directions measured.
    paired = k.all(-1)
    relation = e.labels[..., 0] ^ e.labels[..., 1]
    constant = (relation == relation[:, :1, :1]).all((1, 2))
    i = np.arange(len(k))
    eligible = evidence['eligible']
    local = eligible & evidence['clustered']
    route = np.where(eligible, 1+local.astype(int), 0)
    for arr in (maps, *scores.values()):
        if not np.array_equal(arr[:, 3], arr[i, route]):
            raise ValueError('Decoder differs from chosen control')
    if (constant & eligible).any() or (eligible & (evidence['minority'] == 0)).any():
        raise ValueError('Invalid override')
    scores['relation_errors'] = ((maps[..., 0] ^ maps[..., 1]) != relation[:, None]).sum((2, 3))
    scores['changes'] = (maps != maps[:, :1]).sum((2, 3, 4))
    pre = rule.evidence(before, signs)[2]
    info = dict(**evidence, constant=constant, pre_conflict=pre['minority'] > 0,
                use_local=local, use_count=eligible & ~local, vertical=cmd)
    if mask is not None:
        law = relation ^ mask
        if (mask.dtype != np.bool_ or mask.shape != relation.shape
                or not (law == law[:, :1, :1]).all()):
            raise ValueError('Bad synthetic mask')
        info['observed_before'] = (mask & before.all(-1)).sum((1, 2))
        info['observed_after'] = (mask & paired).sum((1, 2))
        scores['exception_errors'] = ((maps ^ e.labels[:, None]) & mask[:, None, ..., None]).sum((2, 3, 4))
    h = sha256()
    bridge131._hash(h, e.labels, e.boards[:, :4], e.bits[:, :4], *proxies, before, signs,
                    cmd, panel, reply, k, x, maps, e.start, e.commands,
                    *(info[key] for key in sorted(info)), *(scores[key] for key in sorted(scores)))
    if mask is not None:
        bridge131._hash(h, mask)
    common = sha256()
    bridge131._hash(common, e.labels[..., 0], relation if mask is None else law,
                    e.boards, e.bits, e.start, e.commands, *proxies)
    return scores, info, h.digest(), common.digest()
