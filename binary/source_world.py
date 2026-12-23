"""Paired observations with hidden shared errors. Only the evaluator sees groups."""
import numpy as np

from evidence_world import table

PROFILES = ((4,3,2,2,1), (5,3,2,1,1), (3,3,3,2,1))
DEVICES = 12


def groups(seed, rewired=False):
    """Device-to-source map for this world. Rewiring preserves the group sizes."""
    sizes = PROFILES[seed % len(PROFILES)]
    rng = np.random.default_rng([88101,seed,int(rewired)])
    return rng.permutation(np.repeat(np.arange(len(sizes)),sizes)).tolist()


def sample(seed, factors, split, mode='shared', *, flip_group=None):
    """Return exact initial comparisons and one potential reading per device.

    All modes share device priority, chosen gates and 3% local errors. The 12%
    upstream errors are shared by group, by all devices or by none. A paired
    intervention toggles one upstream bit while holding every other draw fixed.
    In independent mode each device has its own source ID. In global mode the
    only source ID is zero.
    """
    if isinstance(split,bool) or not isinstance(split,(int,np.integer)) or split < 0:
        raise ValueError('Expected a nonnegative integer split key')
    f = np.asarray(factors)
    if f.ndim != 2 or f.shape[1] != 3 or not ((f == 0) | (f == 1)).all():
        raise ValueError('Expected rows of three bits')
    if mode == 'independent':
        upstream = np.arange(DEVICES)
    elif mode == 'global':
        upstream = np.zeros(DEVICES,dtype=int)
    elif mode in ('shared','rewired'):
        upstream = np.array(groups(seed,mode=='rewired'))
    else:
        raise ValueError('Unknown noise mode')

    readings = table(seed)
    state = f.astype(np.uint8) @ [4,2,1]
    n = len(state)
    panel = np.full((n,9),-1,np.int8)
    panel[:,:3] = readings[state,:3]
    # A state and its complement have identical available gates. Selecting a
    # gate therefore conveys no information about which twin is the truth.
    options = np.nonzero(readings != readings[::-1])[1].reshape(8,3)
    rng = np.random.default_rng([88102,seed,split])
    size = (n,DEVICES)
    sensor = options[state[:,None],rng.integers(3,size=size)].astype(np.uint8)
    order = rng.permuted(np.broadcast_to(np.arange(DEVICES),size), axis=1)
    local = rng.integers(100,size=size) < 3
    errors = rng.integers(100,size=size) < 12
    if flip_group is not None:
        if (isinstance(flip_group,bool) or not isinstance(flip_group,(int,np.integer))
                or flip_group not in upstream):
            raise ValueError('No such source ID')
        errors[:,flip_group] ^= True
    bits = readings[state[:,None],sensor] ^ errors[:,upstream] ^ local
    return dict(panel=panel,sensor=sensor,bits=bits,order=order)
