"""Simulator for anonymous interventions on a resettable system.

Only the calibration records and available action IDs go to the learner.
Physical wiring and English descriptions are for evaluation and inspection.
"""
import numpy as np

from recovery_verify import key


_LABELS = ('Toggle vision', 'Toggle audio', 'Toggle touch',
           'Swap vision and audio', 'Swap vision and touch', 'Swap audio and touch',
           'Invert all three', 'Rotate bits left', 'Rotate bits right',
           'Set vision to zero', 'Set audio to zero', 'Set touch to zero')


def _order(seed):
    ordinary = np.random.default_rng([88401,seed]).permutation(9)
    anchors = np.random.default_rng([88404,seed]).permutation(3)+9
    return np.r_[ordinary,anchors]


def describe(seed):
    """Human-readable menu labels, indexed by anonymous action ID."""
    return [_LABELS[i] for i in _order(seed)]


def physical_moves(seed):
    """Return next physical state indexed by action and 4*V + 2*A + T."""
    x = np.arange(8,dtype=np.uint8)
    v,a,t = x>>2,(x>>1)&1,x&1
    # The first nine maps commute with complement. The extra three physically
    # fix one bit, breaking that symmetry regardless of the incoming state.
    table = np.stack([x^4, x^2, x^1,
                      4*a+2*v+t, 4*t+2*a+v, 4*v+2*t+a,
                      x^7, 4*a+2*t+v, 4*t+2*v+a, x&3, x&5, x&6])
    return table[_order(seed)]


def moves(seed):
    """Apply the physical interventions in the saved model's internal coordinates."""
    _,lookup = key(seed)
    return lookup[physical_moves(seed)[:,np.argsort(lookup)]]


def _integer(value):
    return isinstance(value,(int,np.integer)) and not isinstance(value,bool)


def calibrate(seed,repeats=31,noise=10):
    """Randomized single actions with trusted starts and noisy successor bits.

    Each (action, state) pair occurs equally often. Each bit of each successor
    has a fresh noise draw. No multi-action trajectories are provided.
    """
    if not _integer(repeats) or repeats<1:
        raise ValueError('Expected a positive repeat count')
    if not _integer(noise) or not 0<=noise<=100:
        raise ValueError('Expected noise in whole percent')
    rng = np.random.default_rng([88402,seed])
    transition = moves(seed)
    actions,states = np.indices(transition.shape,dtype=np.uint8)
    order = rng.permutation(np.tile(np.arange(transition.size),int(repeats)))
    action = actions.ravel()[order]
    before = states.ravel()[order]
    flipped = rng.integers(100,size=(len(order),3))<noise
    errors = flipped.astype(np.uint8) @ np.array([4,2,1],np.uint8)
    return dict(before=before,action=action,after=transition[action,before]^errors)


def menus(seed,n):
    """Draw three reversible moves per case. Reuse that row for both twins."""
    if not _integer(n) or n<0:
        raise ValueError('Expected a nonnegative number of cases')
    rng = np.random.default_rng([88403,seed])
    ids = np.arange(9,dtype=np.uint8)
    return rng.permuted(np.broadcast_to(ids,(int(n),len(ids))),axis=1)[:,:3].copy()
