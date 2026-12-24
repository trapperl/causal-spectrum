"""093. Keep compiled rules while recycling a single workspace of counts."""
import re
import numpy as np

import continual_memory as mem
import frontier_flow as flow


# (prediction slots, recycle all but the newest slot's counts)
METHODS = dict(compact3=(3,True),dense2=(2,False),dense3=(3,False),compact2=(2,True))


def _check(ok,field):
    if not ok:
        raise ValueError('Invalid pressure memory '+field)


def footprint(capacity,compact):
    # Charge each stream a full copy of the three pretrained tables and the
    # ten int32 addresses even though the experiment shares them in a batch.
    # Per stream also include active and cursor int64, one coverage byte per slot.
    return (3+capacity)*mem.K + (1 if compact else capacity)*mem.K*3*8 + 40+16+capacity


BUDGET = footprint(*METHODS['dense2'])


class Compact(mem.Bank):
    """Only the last allocation is writable. The other entries retain predictions."""
    def __init__(self,devices,lut,shifts,n,capacity):
        _check(capacity in (2,3),'slot count')
        super().__init__(devices,lut,shifts,n,capacity=1)
        self.capacity = capacity
        self.table = np.full((n,capacity,mem.K),mem.EMPTY,np.uint8)
        self.coverage = np.zeros((n,capacity),np.uint8)

    def observe(self,pending,seen):
        _check(not self.frozen and pending.owner is self and pending.step==self.steps,
               'frozen, foreign or stale feedback')
        _check(seen.shape==pending.keys.shape and seen.dtype==np.uint8 and seen.max()<=2,
               'observation')
        y = flow._inside(seen)
        errors = (flow._inside(pending.options)!=y[:,None]).sum((2,3))
        choice,error = errors.argmin(1),errors.min(1)
        # The cursor still assigns logical slots circularly. Its predecessor is
        # the unique current count owner, if a table has ever been created.
        owner = (self.cursor-1)%self.capacity
        surprise = 100*error>5*flow.INSIDE
        refine = (100*error>flow.INSIDE) & ~surprise & (choice==owner+3)
        bit = 1 << pending.command
        extend = (self.active==owner+3) & ((self.coverage[np.arange(self.n),owner]&bit)==0)
        created = surprise & ~extend
        updated = surprise | refine
        idx = np.flatnonzero(updated)
        if len(idx):
            reset = created[idx]
            slot = np.where(reset,self.cursor[idx],owner[idx])
            before = self.counts[idx,0]
            before[reset] = 0
            keys = flow._inside(pending.keys)[idx].reshape(len(idx),-1)
            counts,votes = self._compare('update',(before,keys,y[idx].reshape(len(idx),-1)))
            self.counts[idx,0] = counts
            self.table[idx,slot] = votes.argmax(2)
            self.coverage[idx,slot] = np.where(reset,0,self.coverage[idx,slot]) | bit[idx]
            self.cursor[created] = (self.cursor[created]+1)%self.capacity
            choice[idx] = slot+3
        self.active = choice.copy()
        self.steps += 1
        self.updates += len(idx)
        self.creations += int(created.sum())
        for a in (choice.astype('u1'),created,updated,error.astype('<u2')):
            self.trace.update(a)
        return dict(choice=choice,created=created,updated=updated,error=error)


def record(bank,compact):
    r = bank.record()
    # Exclude transient work arrays and audit hashes from the persistent model.
    n = bank.n
    used = (bank.base.nbytes+4*len(bank.shifts)+
            (bank.table.nbytes+bank.counts.nbytes+bank.coverage.nbytes+
             bank.active.nbytes+bank.cursor.nbytes)//n)
    _check(used==footprint(bank.capacity,compact),'byte accounting')
    if compact or bank.capacity==2:
        _check(used<=BUDGET,'budget')
    return dict(**r,compact=compact,bytes_per_world=used)


def verify(r,n,capacity,compact,steps,devices):
    _check(r['boards']==n and r['capacity']==capacity and not r['masked']
           and r['compact'] is compact and r['steps']==steps and r['predictions']==2*steps-1
           and r['lookup_cells']==(2*steps-1)*n*(3+capacity)*flow.SIDE**2
           and r['table_bytes']==mem.K*(n*capacity+3)
           and r['count_bytes']==mem.K*n*(1 if compact else capacity)*24
           and r['bytes_per_world']==footprint(capacity,compact)
           and (r['bytes_per_world']<=BUDGET)==(compact or capacity==2),'layout')
    _check(0<=r['occupied']<=min(n*capacity,r['creations']) and
           r['creations']<=r['updates']<=steps*n and r['update_votes']==r['updates']*mem.K*3,
           'event totals')
    _check(all(re.fullmatch('[a-f0-9]{64}',r[k+'_sha256']) for k in ('state','trace')),'digest')
    t = r['timings_ns']
    _check(set(t)=={'lookup','update'} and all(set(v)==set(devices) for v in t.values())
           and all(type(v) is int and (v>0 if k=='lookup' or r['updates'] else v==0)
                   for k,values in t.items() for v in values.values()),'timings')


def replay(log,commands,capacity,compact):
    """Reconstruct allocations, coverage, evictions and permitted updates."""
    steps,n = commands.shape
    totals = np.zeros(n,dtype=int)
    for i in range(n):
        known = {}
        last,writer = 0,None
        for t in range(steps):
            flags,err = map(int,log[t,i])
            slot,add,write = flags%8,bool(flags&8),bool(flags&16)
            act = int(commands[t,i])
            _check(flags<32 and slot<3+capacity and 0<=err<=flow.INSIDE,'event range')
            if 100*err>5*flow.INSIDE:
                if (last in known and (not compact or last==writer)
                        and act not in known[last]):
                    _check((slot,add,write)==(last,False,True),'extension')
                else:
                    writer = 3+int(totals[i])%capacity
                    _check((slot,add,write)==(writer,True,True),'replacement')
                    totals[i] += 1
                    known[slot] = set()
            else:
                allow = slot in known and (not compact or slot==writer)
                _check(not add and write==(allow and 100*err>flow.INSIDE),'refinement')
            _check(slot<3 or slot in known,'empty slot')
            if write:
                known[slot].add(act)
            last = slot
    return totals
