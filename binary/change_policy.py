"""An integer decoder for delayed evidence about two competing memories."""
import numpy as np

from defer_policy import votes
from logic_rules import masks


def catalogue(tapes):
    """Keep one example of each distinct prediction signature in training."""
    bits = np.asarray(tapes)
    if bits.ndim != 2 or not bits.size or not np.isin(bits,[0,1]).all():
        raise ValueError('Expected nonempty binary reference tapes')
    # Rows are trajectories. A bit says the reference differs from the first guess.
    keys = masks(bits.T)
    representatives = dict(zip(keys,bits.tolist()))
    return [representatives[key] for key in sorted(representatives)]


def history(tapes):
    x = np.asarray(tapes,np.int16)
    transitions = x[:,1:] != x[:,:-1]
    return 2*x[:,0] + transitions.any(1),transitions.sum(1,dtype=np.int16)


def evidence(ctx,pair,first,reports):
    """Each source gets at most one net vote at a timestamp. Orient to first."""
    n,t,devices,_ = reports.shape
    if (n,2)!=pair.shape or not (pair==first[:,None]).any(1).all():
        raise ValueError('A proposal must belong to its own candidate pair')
    p = np.repeat(pair,t,axis=0)
    rows = np.arange(n*t)
    group_votes = np.zeros((n*t,len(ctx['labels'])),np.int16)
    for j in range(devices):
        group,sign = votes(ctx,p,reports[:,:,j].reshape(-1,3))
        group_votes[rows,group] += sign
    orientation = np.where(first==pair[:,1],1,-1).astype(np.int16)
    return np.sign(group_votes).sum(1,dtype=np.int16).reshape(n,t)*orientation[:,None]


def compare(support,book,visible=None):
    """Compare only observed times. Return best score and path per diagnosis.

    Mark a tie across different histories on the *visible signature* even
    when a learned preference would otherwise break the tie.
    """
    x = np.asarray(book,np.int16)
    if (support.ndim!=2 or support.shape[1]!=x.shape[1] or
            support.dtype.kind!='i' or (np.abs(support.astype(int))>3).any()):
        raise ValueError('Expected signed support from up to three reports per tick')
    if visible is None:
        visible = np.ones(x.shape[1],bool)
    visible = np.asarray(visible)
    if visible.shape!=(x.shape[1],) or visible.dtype!=bool:
        raise ValueError('Expected one visibility bit per timestamp')
    label,changes = history(x)
    if set(label)!={0,1,2,3} or (changes>1).any():
        raise ValueError('This decoder requires all four classes and at most one change')
    visible_bits = x[:,visible]
    keys = masks(visible_bits.T) if visible.any() else [0]*len(x)
    collision = np.array([any(k==other and label[i]!=label[j]
                              for j,other in enumerate(keys)) for i,k in enumerate(keys)])
    # The score is agreements minus disagreements after pooling source votes.
    raw = support[:,visible].astype(np.int16) @ (1-2*visible_bits.T)
    when = np.where(changes,np.argmax(x[:,1:]!=x[:,:-1],axis=1)+1,0)
    scores = np.empty((len(raw),4),np.int16)
    times = np.empty_like(scores)
    ambiguous = np.empty_like(scores,bool)
    for c in range(4):
        ix = np.flatnonzero(label==c)
        ix = ix[np.argsort(when[ix])]
        s = raw[:,ix]
        scores[:,c] = s.max(1)
        times[:,c] = when[ix[s.argmax(1)]]
        ambiguous[:,c] = ((s==scores[:,c,None]) & collision[ix]).any(1)
    return scores,times,ambiguous


def decode(comparison,policy):
    scores,times,ambiguous = comparison
    adjusted = scores.copy()
    adjusted[:,1::2] -= policy['penalty']
    forced = adjusted.argmax(1)
    ix = np.arange(len(forced)),forced
    gap = adjusted[ix]-np.partition(adjusted,2,axis=1)[:,2]
    wait = (gap<=policy['threshold']) | ambiguous[ix]
    return dict(choice=np.where(wait,-1,forced),estimate=np.where(wait,-1,times[ix]),
                gap=gap,forced=forced,ambiguous=ambiguous[ix],scores=adjusted)


def predict(support,policy,visible=None):
    return decode(compare(support,policy['book'],visible),policy)


def current(first,pair,choice):
    """Only a resolved history may write to the recurrent state."""
    wrong_now = ((choice//2) ^ (choice%2))==1
    right = (first==pair[:,1]) ^ wrong_now
    return np.where(choice<0,-1,pair[np.arange(len(pair)),right.astype(int)].astype(int))
