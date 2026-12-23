"""Learn how additional observations relate to the saved model's memory.

The training interface gets histories, ordinary events and anonymous readings.
It never gets the true sensory factors, error flags, times or output labels.
"""
import numpy as np

from logic_rules import fit, predict
from sense_memory import remember


def grouping(model):
    """One edit per group changes all its tied implementations together."""
    return np.repeat(np.eye(len(model['groups']),dtype=np.uint8),
                     [len(g) for g in model['groups']], axis=1)


def codes(model, state):
    """Pack oriented group summaries, least significant group first."""
    if not 1 <= len(model['groups']) <= 8:
        raise ValueError('Expected one to eight binary groups')
    value = np.zeros(state.shape[:-1],dtype=np.uint8)
    start = 0
    for i,g in enumerate(model['groups']):
        bits = state[...,start:start+len(g)] ^ np.array([p[2] for p in g],np.uint8)
        if not (bits == bits[...,:1]).all():
            raise ValueError('Ambiguous summary, cannot test a one-bit edit')
        value |= bits[...,0] << i
        start += len(g)
    return value


def states(model, initial, events):
    """Ordinary frozen recurrence. No inspection signals."""
    current = remember(model,initial)
    out = []
    for t in range(events.shape[1]):
        current = remember(model,events[:,t:t+1],current)
        out.append(current)
    return np.stack(out,axis=1)


def fit_checks(model, initial, events, sensors, bits, count):
    """Keep a nonconstant response table only if both halves learn it independently."""
    width = len(model['groups'])
    domain = ((np.arange(1 << width)[:,None] >> np.arange(width)) & 1).astype(np.uint8)
    x = domain[codes(model,states(model,initial,events))]
    tables = []
    for j in range(count):
        halves = []
        for rows in np.array_split(np.arange(len(x)),2):
            active = sensors[rows] == j
            if not active.any():
                break
            rule = fit(x[rows][active],bits[rows][active][:,None],width=width,mode='robust')
            halves.append(predict(rule,domain)[:,0].tolist())
        if len(halves)==2 and halves[0]==halves[1] and set(halves[0])=={0,1}:
            tables.append(halves[0])
        else:
            tables.append([-1]*len(domain))
    return tables


def votes(tables, width):
    """A reading votes only when two candidate states predict different answers."""
    y = np.array(tables,dtype=np.int8)
    if y.ndim != 2 or y.shape[1] != 1 << width or not np.isin(y,[-1,0,1]).all():
        raise ValueError('Invalid observation table')
    other = y[:,np.arange(y.shape[1])[:,None] ^ (1 << np.arange(width))]
    base = y[:,:,None]
    difference = np.where((base >= 0) & (other >= 0),other-base,0)
    # Indices are sensor, reading value, current state and proposed group.
    return np.stack([-difference,difference],axis=1)


def representatives(tables):
    """For each reference and proposal find its nearest equivalent.

    A signature is the column of predicted readings for one state. On a tie
    keep the proposal. No target or physical sensor identity enters this map.
    """
    signatures = np.asarray(tables).T
    n = len(signatures)
    dest = np.tile(np.arange(n,dtype=np.uint8),(n,1))
    for row in range(n):
        equiv = np.flatnonzero((signatures == signatures[row]).all(1))
        for ref in range(n):
            dist = [(ref ^ int(j)).bit_count() for j in equiv]
            best = min(dist)
            if dist.count(best) == 1:
                dest[ref,row] = equiv[dist.index(best)]
    return dest


def run(model, policy, initial, events, sensors, bits):
    """Read once in order. A committed edit changes the actual next recurrent state."""
    n, steps = events.shape[:2]
    if sensors.shape != (n,steps) or bits.shape != sensors.shape:
        raise ValueError('Expected one observation per row and frame')
    limit = policy['threshold']
    width = len(model['groups'])
    delta = votes(policy['tables'],width)
    if limit < 1 or not np.isin(bits,[0,1]).all() or sensors.min()<0 or sensors.max()>=len(delta):
        raise ValueError('Bad threshold, sensor or bit')
    if sensors.dtype.kind not in 'ui' or bits.dtype.kind not in 'uib':
        raise ValueError('Expected integer sensor indices and binary values')
    bits = bits.astype(np.uint8,copy=False)
    changes = grouping(model)
    state = remember(model,initial)
    nearest = policy.get('nearest',False)
    if nearest:
        reference = state.copy()
        dest = representatives(policy['tables'])
        mask = (np.arange(1 << width)[:,None] >> np.arange(width)) & 1
        edits = (mask @ changes).astype(np.uint8)
    evidence = np.zeros((n,width),np.int32)
    trace = np.empty((n,steps,state.shape[1]),np.uint8)
    actions = np.full((n,steps),-1,np.int8)
    peaks = np.zeros(n,np.int32)
    for t in range(steps):
        state = remember(model,events[:,t:t+1],state)
        value = codes(model,state)
        evidence = np.maximum(0,evidence+delta[sensors[:,t],bits[:,t],value])
        best = evidence.max(1)
        unique = ((evidence == best[:,None]).sum(1) == 1)
        peaks = np.maximum(peaks,best*unique)
        commit = (best >= limit) & unique
        chosen = evidence[commit].argmax(1)
        if nearest:
            # A second copy follows the SAME observations, including any errors.
            reference = remember(model,events[:,t:t+1],reference)
            if commit.any():
                old = value[commit]
                proposal = old ^ (1 << chosen)
                new = dest[codes(model,reference[commit]),proposal]
                state[commit] ^= edits[old ^ new]
        else:
            state[commit] ^= changes[chosen]
        # Log the winning single-flip proposal before equivalence resolution.
        actions[commit,t] = chosen
        evidence[commit] = 0
        trace[:,t] = state
    return trace, actions, peaks


def calibrate(model, tables, initial, events, sensors, bits, per_cent=1):
    """Smallest threshold with at most the chosen clean episode edit rate."""
    if not 0 <= per_cent <= 100:
        raise ValueError('Invalid false alarm budget')
    frozen = dict(tables=tables,threshold=events.shape[1]+1)
    _,_,peaks = run(model,frozen,initial,events,sensors,bits)
    threshold = 1
    while 100*int((peaks >= threshold).sum()) > per_cent*len(peaks):
        threshold += 1
    return dict(tables=tables,threshold=threshold,calibration_n=len(peaks),
                calibration_edits=int((peaks>=threshold).sum()),budget_percent=per_cent)
