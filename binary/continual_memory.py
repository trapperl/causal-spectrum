"""091–092. Choose stored transitions or allocate integer count tables from feedback."""
from dataclasses import dataclass
from hashlib import sha256
import re

import numpy as np

import adapt_law as voters
import frontier_flow as flow
import shared_run

K = voters.KEYS
FAMILIAR = 3
EMPTY = 255  # outside the cell alphabet, so a free slot cannot match an observation


def _check(ok, label):
    if not ok:
        raise ValueError('Invalid rule memory '+label)


def _lookup(forced, command, shifts, base, table, masked, cuda):
    n, capacity = table.shape[:2]
    if cuda:
        import torch
        def tensor(a):
            return torch.as_tensor(a if a.flags.writeable else a.copy(),device='cuda')
        flat = tensor(forced).flatten(1)
        action = tensor(command)
        base,table = tensor(base),tensor(table)
        keys = torch.zeros_like(flat,dtype=torch.int32)
    else:
        flat = forced.reshape(n,-1)
        action = command
        keys = np.zeros_like(flat,dtype=np.int32)
    # Compile the same ten inputs as 089. Removing the command trit affects
    # only the learned tables. The three frozen candidates still receive it.
    place = 0
    for i,lag in enumerate(shifts):
        keys *= 3
        if lag is None:
            keys += action[:,None]
            place = 3**(len(shifts)-i-1)
        else:
            keys += torch.roll(flat,-lag,1) if cuda else np.roll(flat,-lag,axis=1)
    if cuda:
        original = base[:,keys.long()].transpose(0,1)
        if masked:
            keys = keys - action.int()[:,None]*place
        learned = torch.gather(table,2,keys.long()[:,None].expand(-1,capacity,-1))
        out = torch.cat((original,learned),dim=1)
        keys,out = keys.cpu().numpy(),out.cpu().numpy()
    else:
        original = base[:,keys].transpose(1,0,2)
        if masked:
            keys = keys - action.astype('i4')[:,None]*place
        learned = np.take_along_axis(table,keys[:,None],axis=2)
        out = np.concatenate((original,learned),axis=1)
    return keys.reshape(forced.shape),out.reshape(n,FAMILIAR+capacity,*forced.shape[1:])


@dataclass(frozen=True)
class Prediction:
    owner: object
    step: int
    keys: np.ndarray
    options: np.ndarray
    command: np.ndarray


class Bank:
    """Independent memory per stream. Prediction never changes learned state."""
    def __init__(self,devices,lut,shifts,n,capacity=4,masked=False):
        _check(0<=capacity<=4 and n>0 and len(shifts)==10,'configuration')
        _check(lut.shape==(3*K,) and lut.dtype==np.uint8 and lut.max()<=2,'base')
        self.n,self.capacity,self.masked = n,capacity,masked
        self.shifts = tuple(shifts)
        self.base = lut.reshape(27,3,-1).transpose(1,0,2).reshape(3,K).copy()
        self.table = np.full((n,capacity,K),EMPTY,np.uint8)
        self.counts = np.zeros((n,capacity,K,3),np.int64)
        self.coverage = np.zeros((n,capacity),np.uint8)
        self.cursor = np.zeros(n,np.int64)
        self.active = np.zeros(n,np.int64)
        self.times = {key:{d:0 for d in devices} for key in ('lookup','update')}
        self.trace = sha256()
        self.steps = self.predictions = self.updates = self.creations = 0
        self.frozen = False

    def _compare(self,kind,args):
        times = self.times[kind]
        for device in times:
            if kind=='lookup':
                value,ns = shared_run.timed(device,_lookup,*args,device=='cuda')
            else:
                update = voters._cpu_update if device=='cpu' else voters._cuda_update
                value,ns = shared_run.timed(device,update,*args)
            times[device] += ns
            if device=='cpu':
                reference = value
            else:
                _check(all(np.array_equal(a,b) for a,b in zip(reference,value,strict=True)),
                       'CPU/CUDA '+kind)
        for a in reference:
            self.trace.update(np.ascontiguousarray(a))
        return reference

    def predict(self,forced,cmd):
        _check(forced.dtype==np.uint8 and forced.shape==(self.n,flow.SIDE,flow.SIDE) and
               cmd.shape==(self.n,) and np.isin(cmd,[0,1]).all(),'input')
        command = cmd.astype(np.uint8,copy=True)
        keys,options = self._compare('lookup',(forced,command,self.shifts,
                                              self.base,self.table,self.masked))
        if self.masked:
            command.fill(0)
        pred = options[np.arange(self.n),self.active]
        # Only the visible outer walls are copied. Interior scores exclude
        # these walls and the externally edited top and bottom rows.
        pred[:,[0,-1]] = forced[:,[0,-1]]
        pred[:,:,[0,-1]] = forced[:,:,[0,-1]]
        for a in (keys,options,pred,command):
            a.setflags(write=False)
        self.predictions += 1
        self.trace.update(pred)
        return pred,Prediction(self,self.steps,keys,options,command)

    def observe(self,pending,seen):
        _check(not self.frozen and pending.owner is self and pending.step==self.steps,
               'frozen, foreign or stale feedback')
        _check(seen.shape==pending.keys.shape and seen.dtype==np.uint8 and seen.max()<=2,
               'observation')
        y = flow._inside(seen)
        errors = (flow._inside(pending.options)!=y[:,None]).sum((2,3))
        choice = errors.argmin(1)
        error = errors.min(1)
        created = np.zeros(self.n,bool)
        # A moderate residual can refine the closest learned explanation.
        # Reserve an entirely new slot for a large, unexplained change.
        surprise = 100*error>5*flow.INSIDE
        refine = (100*error>flow.INSIDE) & ~surprise & (choice>=FAMILIAR)
        updated = (surprise | refine) & (self.capacity>0)
        idx = np.flatnonzero(updated)
        if len(idx):
            bit = 1 << pending.command[idx]
            prev = self.active[idx]-FAMILIAR
            extend = (prev>=0) & ((self.coverage[idx,prev.clip(0)] & bit)==0)
            slot = np.where(refine[idx],choice[idx]-FAMILIAR,
                            np.where(extend,prev,self.cursor[idx]))
            reset = surprise[idx] & ~extend
            new = idx[reset]
            created[new] = True
            self.cursor[new] = (self.cursor[new]+1)%self.capacity
            before = self.counts[idx,slot]
            before[reset] = 0
            keys = flow._inside(pending.keys)[idx].reshape(len(idx),-1)
            counts,votes = self._compare('update',(before,keys,y[idx].reshape(len(idx),-1)))
            self.counts[idx,slot] = counts
            self.table[idx,slot] = votes.argmax(2)
            self.coverage[idx,slot] = np.where(reset,0,self.coverage[idx,slot]) | bit
            choice[idx] = slot+FAMILIAR
        self.active = choice.copy()
        self.steps += 1
        self.updates += len(idx)
        self.creations += int(created.sum())
        for a in (choice.astype('u1'),created,updated,error.astype('<u2')):
            self.trace.update(a)
        return dict(choice=choice,created=created,updated=updated,error=error)

    def _state(self):
        h = sha256()
        for a in (self.base,self.active,self.cursor,self.coverage,self.table,self.counts):
            h.update(a)
        return h.hexdigest()

    def freeze(self):
        self.frozen = True
        for a in (self.base,self.active,self.cursor,self.coverage,self.table,self.counts):
            a.setflags(write=False)
        return self._state()

    def record(self):
        return dict(boards=self.n,capacity=self.capacity,masked=self.masked,
                    steps=self.steps,predictions=self.predictions,
                    creations=self.creations,updates=self.updates,
                    occupied=int((self.coverage!=0).sum()),
                    lookup_cells=self.predictions*self.n*(3+self.capacity)*flow.SIDE**2,
                    update_votes=self.updates*K*3,
                    table_bytes=self.table.nbytes+self.base.nbytes,count_bytes=self.counts.nbytes,
                    trace_sha256=self.trace.hexdigest(),state_sha256=self._state(),
                    timings_ns=self.times)


def verify(record,n,capacity,masked,steps,predictions,devices):
    r = record
    _check(r['boards']==n and r['capacity']==capacity and r['masked'] is masked and
           r['steps']==steps and r['predictions']==predictions and
           r['lookup_cells']==predictions*n*(3+capacity)*flow.SIDE**2 and
           r['table_bytes']==K*(n*capacity+3) and r['count_bytes']==K*n*capacity*24,
           'layout')
    _check(all(type(r[k]) is int for k in ('occupied','creations','updates')) and
           0<=r['occupied']<=min(n*capacity,r['creations']) and
           (r['occupied']==0)==(r['creations']==0) and
           r['creations']<=r['updates']<=steps*n and (r['creations']==0)==(r['updates']==0)
           and r['update_votes']==r['updates']*K*3,'event counts')
    _check(all(re.fullmatch('[a-f0-9]{64}',r[k+'_sha256']) for k in ('state','trace')),'digest')
    t = r['timings_ns']
    _check(set(t)=={'lookup','update'} and all(set(v)==set(devices) for v in t.values())
           and all(type(v) is int and (v>0 if k=='lookup' or r['updates'] else v==0)
                   for k,values in t.items() for v in values.values()),'timings')


def replay(choice,created,updated,error,cmd,capacity,masked):
    """Check routing and replacement from the log, independent of model execution.

    A log records the minimum residual and selected code, not every candidate
    error. This verifies policy consistency, not optimality of the logged choice.
    """
    steps,n = choice.shape
    _check(all(x.shape==(steps,n) for x in (created,updated,error,cmd)),'log shape')
    occupied = 0
    for i in range(n):
        active,cursor = 0,0
        known = {}
        for t in range(steps):
            code,add,write,miss,act = (int(x[t,i]) for x in (choice,created,updated,error,cmd))
            _check(0<=code<3+capacity and 0<=miss<=flow.INSIDE and act in (0,1),'log range')
            if masked:
                act = 0
            if capacity and 100*miss>5*flow.INSIDE:
                if active in known and act not in known[active]:
                    _check((code,add,write)==(active,0,1),'extension')
                else:
                    _check((code,add,write)==(3+cursor,1,1),'creation')
                    known[code] = set()
                    cursor = (cursor+1)%capacity
            else:
                refine = int(code>=3 and 100*miss>flow.INSIDE)
                _check((add,write)==(0,refine),'refinement')
            _check(code<3 or code in known,'slot availability')
            if write:
                known[code].add(act)
            active = code
        occupied += len(known)
    return occupied
