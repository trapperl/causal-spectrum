"""Matched continuations after three initial device readings of a fixed state."""
import numpy as np

from recovery_train import checkpoint
from sense_memory import remember
from sense_world import make
from source_world import DEVICES, sample

STEPS = 24
INITIAL = 3


def stream(seed, split='long', repeats=10, key=43, mode='shared'):
    """Build paired streams with and without later informative devices.

    Each report is (device, sensor, bit). Only panel, initial and one timed
    sequence are observations. Factors, reference and returning are scoring
    keys. The ordering, masks and timing are shared across noise modes.
    """
    if (isinstance(repeats,bool) or not isinstance(repeats,(int,np.integer))
            or repeats < 1):
        raise ValueError('Expected a positive count of repeats')
    x,f,_ = make(seed,split)
    factors = np.tile(f,(repeats,1))
    reference = np.tile(remember(checkpoint(seed),x),(repeats,1))
    bank = sample(seed,factors,key,mode)
    order = bank['order']
    n = len(order)
    rows = np.arange(n)[:,None]
    reports = np.stack([order,bank['sensor'][rows,order],
                        bank['bits'][rows,order]],axis=2).astype(np.int8)
    initial = reports[:,:INITIAL].copy()

    # A repeated report retains its original error. A quarter of the time
    # replace it with a noisy comparison shared by the two candidate states.
    rng = np.random.default_rng([88201,seed,key])
    shape = (n,STEPS)
    echo = initial[rows,rng.integers(INITIAL,size=shape)]
    r,t = np.nonzero(rng.integers(4,size=shape)==0)
    device = rng.integers(DEVICES,size=len(r))
    sensor = rng.integers(3,size=len(r))
    # Same marginal noise as source_world, with independent draws.
    flips = rng.integers(10000,size=len(r)) < 1428
    echo[r,t] = np.column_stack([device,sensor,bank['panel'][r,sensor]^flips])

    # No return in ticks 1 to 4. Sample nine distinct later positions
    # without revealing the schedule or which devices share an upstream.
    slots = np.broadcast_to(np.arange(4,STEPS),(n,STEPS-4))
    times = np.sort(rng.permuted(slots,axis=1)[:,:DEVICES-INITIAL],axis=1)
    follow = echo.copy()
    follow[rows,times] = reports[:,INITIAL:]
    returning = rng.integers(5,size=n)<4
    mix = np.where(returning[:,None,None],follow,echo)
    return dict(panel=bank['panel'],initial=initial,echo=echo,follow=follow,
                mix=mix,returning=returning,factors=factors,reference=reference)
