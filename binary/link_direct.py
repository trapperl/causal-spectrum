"""Finite command outcomes and matched response classes. Integer arithmetic only."""
import numpy as np

from link_spectrum import MENU, error, wrap


def _int(x):
    a = np.asarray(x)
    if a.dtype.kind != 'i':
        raise ValueError("signed integer array expected")
    return a.astype(np.int64, copy=False)


def compress(table):
    """Equality of joint responses at EVERY action for deterministic rows."""
    a = _int(table)
    if a.ndim != 3 or a.shape[1:] != (len(MENU), 2):
        raise ValueError('incomplete command panel')
    if not len(a):
        raise ValueError('empty command panel')
    # Each response is deterministic, so canonical rows are just joint tuples.
    # Compare all bytes of every command, with no truncation or hash collisions.
    flat = np.ascontiguousarray(a).reshape(len(a), -1)
    keys = flat.view(np.dtype((np.void, flat.strides[0]))).ravel()
    _, first, index = np.unique(keys, return_index=True, return_inverse=True)
    unique = a[first]
    if not np.array_equal(unique[index], a):
        raise AssertionError('invalid response substitution')
    return unique, index


class Atlas:
    """Record the whole menu at each reset. Never scale a pulse by its size."""
    def __init__(self, bench, ref, bins=512):
        self.ref = _int(ref)
        if (self.ref.ndim != 2 or self.ref.shape[1] != 4 or not len(self.ref)
                or type(bins) is not int or not 1 <= bins <= 2048):
            raise ValueError('invalid reference or number of bins')
        self.bins = bins
        self.spacing = np.array([64, 64, 8, 8], dtype=np.int64)
        self.book = []
        self.drift = []
        self.raw_classes = 0
        self.matches = []
        self.edges = []
        self.count = 0
        for i, center in enumerate(self.ref):
            # A wider range at the final upright hold covers the strike.
            step = self.spacing * (4 if i == len(ref)-1 else 1)
            grid = np.arange(-bins, bins+1, dtype=np.int64)
            x = np.broadcast_to(center, (4, len(grid), 4)).copy()
            for j in range(4):
                x[j,:,j] += step[j] * grid
            states = x.reshape(-1,4)
            measured = _int(bench(states, MENU))
            if measured.shape != (len(states),len(MENU),2):
                raise ValueError('incomplete measurement')
            observed = measured - states[:,None,2:]
            # Matched counterfactuals. Histories with different passive
            # motion can still have identical responses to every command.
            # Retain the passive displacement separately for each context.
            self.raw_classes += len(compress(observed)[0])
            passive = observed[:,20]
            unique, codes = compress(observed - passive[:,None,:])
            if not np.array_equal(observed, passive[:,None,:] + unique[codes]):
                raise AssertionError('lost a measured transition')
            self.count += len(observed) * len(MENU)
            self.matches.append(len(observed)-len(unique))
            if np.max(abs(unique)) > 32767 or np.max(abs(passive)) > (1 << 29):
                raise OverflowError('effect table out of range')
            self.book.append(unique.astype(np.int16))
            self.drift.append(passive.reshape(4,-1,2).astype(np.int32))
            self.edges.append(codes.reshape(4, -1).astype(np.uint16))
        self.edges = np.stack(self.edges)
        self.drift = np.stack(self.drift)

    def audit(self):
        total = sum(len(row) for row in self.book) + sum(self.matches)
        return dict(commands=len(MENU), transitions=self.count, contexts=total,
                    merged=sum(self.matches), classes=total-sum(self.matches),
                    replicated_centers=3*len(self.book), raw_classes=self.raw_classes,
                    bytes=sum(x.nbytes for x in self.book) + self.edges.nbytes + self.drift.nbytes,
                    unpooled_with_same_widths=total*(2*4+len(MENU)*2*2),
                    full_table_bytes=self.count*2*4,
                    step=self.spacing.tolist(), bins_per_side=self.bins)

    def predict(self, state, t, menu=None):
        """Joint command effects via an additive, categorical block model."""
        x = _int(state)
        if x.ndim != 2 or x.shape[1] != 4 or t < 0:
            raise ValueError('invalid time or sensor state')
        t = min(t, len(self.ref)-1)
        step = self.spacing * (4 if t == len(self.ref)-1 else 1)
        b = self.bins
        idx = np.clip((error(x,self.ref[t])+step//2)//step, -b, b) + b
        addresses = self.edges[t][np.arange(4), idx]
        table = self.book[t]
        prior = self.drift[t]
        passive = prior[np.arange(4),idx].sum(axis=1)-3*prior[0,b].astype(np.int64)
        base = self.edges[t,0,b]
        if menu is None:
            shift = table[addresses].sum(axis=1) - 3*table[base].astype(np.int64)
            x = x[:,None,:]
            passive = passive[:,None,:]
        else:
            m = _int(menu)+20
            if m.shape != (len(x),) or np.any(m<0) or np.any(m>40):
                raise ValueError('unknown motor command')
            shift = table[addresses, m[:,None]].sum(axis=1)-3*table[base,m].astype(np.int64)
        speed = x[...,2:]+passive+shift
        return np.concatenate([wrap(x[...,:2]+speed),speed],axis=-1)



class Controller:
    """The only model interface used after measurement. No plant callable."""
    def __init__(self, score, atlas):
        self.score, self.atlas = score, atlas

    def command(self, state, t):
        return self.score.command(_int(state), t)

    def forecast(self, state, command, t):
        return self.atlas.predict(state, t, command)


class Survey:
    """A cheaper experiment-selection rule for the forecast memory only.

    First ask all commands at nine settings per input block. Equal underlying
    effects rounded from two readings can differ by a tick. If the full set
    of intervals is compatible, propose a shared contrast for the interior.
    This is a testable guess. Keep exact measured rows at the anchor settings.
    """
    def __init__(self, instrument):
        self.instrument = instrument
        self.profiles = []
        self.cost = 0

    def __call__(self, states, menu):
        if len(states) % 4 or not np.array_equal(menu, MENU):
            raise ValueError('need four blocks and a complete motor menu')
        width = len(states)//4
        if (width-1) % 8 or width < 9:
            raise ValueError('need eight equal intervals')
        x = states.reshape(4,width,4)
        center = width//2
        anchor = np.arange(0,width,(width-1)//8)
        rest = np.ones(width, dtype=bool)
        rest[anchor] = False
        out = np.empty((4,width,41,2), dtype=np.int64)
        reference = _int(self.instrument(x[:,anchor].reshape(-1,4), menu))
        if reference.shape != (4*len(anchor),41,2):
            raise ValueError('bad instrument response')
        out[:,anchor] = reference.reshape(4,len(anchor),41,2)
        self.cost += len(reference)*41
        contrasts = out[:,anchor] - out[:,anchor,20:21]
        # Intersect all open unit neighborhoods, separately by receiver and
        # intervention. Require the intersection for every joint response.
        shared = np.all(np.ptp(contrasts,axis=1) <= 1,axis=(1,2))
        self.profiles.append(shared.tolist())
        for j in range(4):
            if not rest.any():
                continue
            if shared[j]:
                drift = _int(self.instrument(x[j,rest], menu[20:21]))
                self.cost += len(drift)
                out[j,rest] = drift + (out[j,center]-out[j,center,20])
            else:
                out[j,rest] = _int(self.instrument(x[j,rest], menu))
                self.cost += int(rest.sum())*41
        return out.reshape(-1,41,2)

    def audit(self):
        return dict(measured=self.cost, anchors_per_block=9,
                    blocks_per_axis=np.sum(self.profiles, axis=0).tolist(),
                    contexts=len(self.profiles))
