"""089. Independent online prefix voters, one per board and treatment."""
from hashlib import sha256

import numpy as np

import shared_run
from shared_tables import SCALE, SHRINK

KEYS = 3**10


def _cpu_update(previous, keys, targets):
    """Full ternary counts suffice to reconstruct every shorter prefix table."""
    n = len(previous)
    index = (np.arange(n)[:,None]*KEYS + keys)*3 + targets
    counts = previous + np.bincount(index.ravel(), minlength=previous.size).reshape(previous.shape)
    prior = counts.sum(1,keepdims=True)
    votes = 1 + SCALE*prior//prior.sum(2,keepdims=True)
    for j in range(10):
        rows = 3**(j+1)
        c = counts.reshape(n,rows,-1,3).sum(2)
        unit = SCALE*c//(c.sum(2,keepdims=True)+SHRINK)
        votes = (votes[:,:,None,:] + (unit << j).reshape(n,-1,3,3)).reshape(n,rows,3)
    return counts,votes


def _cuda_update(previous, keys, targets):
    import torch
    def tensor(x):
        return torch.as_tensor(x,device='cuda',dtype=torch.int64)
    def divide(a,b):
        return torch.div(a,b,rounding_mode='floor')
    n = len(previous)
    counts = tensor(previous)
    address = tensor(keys)*3 + tensor(targets)
    counts.view(n,-1).scatter_add_(1,address,torch.ones_like(address))
    prior = counts.sum(1,keepdim=True)
    votes = 1 + divide(SCALE*prior,prior.sum(2,keepdim=True))
    for j in range(10):
        rows = 3**(j+1)
        c = counts.view(n,rows,-1,3).sum(2)
        unit = divide(SCALE*c,c.sum(2,keepdim=True)+SHRINK)
        votes = votes.repeat_interleave(3,dim=1) + unit*(1 << j)
    return counts.cpu().numpy(),votes.cpu().numpy()


def _cpu_lookup(frames, cmd, shifts, table):
    # Paths 0 and 1 run the learned and command-masked predictors. The third
    # path is queried against all familiar laws before selecting its next frame.
    x = frames.reshape(3,len(cmd),-1)
    actions = np.stack([cmd,np.zeros_like(cmd),cmd])
    key = np.zeros_like(x,dtype=np.int32)
    for lag in shifts:
        key *= 3
        key += actions[:,:,None] if lag is None else np.roll(x,-lag,axis=-1)
    k = key.reshape(frames.shape)
    idx = np.arange(2*len(cmd)).reshape(2,len(cmd),1,1)
    a = table[idx,k[:2]]
    b = table[-3:, :][np.arange(3)[:,None,None,None],k[2]]
    return k,np.concatenate([a,b])


def _cuda_lookup(frames, cmd, shifts, table):
    import torch
    x = torch.as_tensor(frames,device='cuda').flatten(-2)
    action = torch.as_tensor(cmd,device='cuda')
    actions = torch.stack([action,torch.zeros_like(action),action])
    key = torch.zeros_like(x,dtype=torch.int32)
    for lag in shifts:
        key.mul_(3)
        key.add_(actions[:,:,None] if lag is None else torch.roll(x,-lag,-1))
    k = key.view(frames.shape)
    # Torch's NumPy bridge expects writable host storage, even for an upload.
    lut = torch.as_tensor(table if table.flags.writeable else table.copy(),device='cuda')
    idx = torch.arange(2*len(cmd),device='cuda').view(2,len(cmd),1,1)
    a = lut[idx,k[:2].long()]
    b = lut[-3:][torch.arange(3,device='cuda')[:,None,None,None],k[2].long()]
    return k.cpu().numpy(),torch.cat([a,b]).cpu().numpy()


class Learner:
    """Get only forced input frames and commands, then feedback on committed steps."""
    def __init__(self, devices, lut, shifts, n):
        # The training material was the fourth trit in 081. Group by its value.
        base = lut.reshape(27,3,-1).transpose(1,0,2).reshape(3,KEYS)
        self.table = np.concatenate([np.repeat(base[:1],2*n,axis=0),base])
        self.counts = np.zeros((2*n,KEYS,3),np.int64)
        self.memory = np.zeros(n,np.uint8)
        self.shifts = shifts
        self.times = {k:{d:0 for d in devices} for k in ('lookup','update')}
        self.trace = sha256()
        self.frozen = False

    def _compare(self, kind, cpu, gpu, *args):
        times = self.times[kind]
        result,ns = shared_run.timed('cpu',cpu,*args)
        times['cpu'] += ns
        if 'cuda' in times:
            other,ns = shared_run.timed('cuda',gpu,*args)
            times['cuda'] += ns
            if not all(np.array_equal(a,b) for a,b in zip(result,other,strict=True)):
                raise ValueError('089 CPU/CUDA mismatch in '+kind)
        for a in result:
            self.trace.update(np.ascontiguousarray(a))
        return result

    def predict(self, forced, command):
        keys,options = self._compare('lookup',_cpu_lookup,_cuda_lookup,
                                     forced,command,self.shifts,self.table)
        selected = options[2+self.memory,np.arange(len(command))]
        preds = np.stack([*options[:2],selected])
        # The outer wall is visible. Only interior dynamics are predicted.
        preds[:,:,[0,-1],:] = forced[:,:,[0,-1],:]
        preds[:,:,:,[0,-1]] = forced[:,:,:,[0,-1]]
        preds.setflags(write=False)
        self.trace.update(preds)
        return preds,(keys[:2],options[2:])

    def observe(self, pending, seen):
        if self.frozen:
            raise ValueError('Frozen transfer')
        keys,options = pending
        n = len(seen)
        self.memory = (options!=seen).sum((2,3)).argmin(0).astype(np.uint8)
        x = keys.reshape(2*n,-1)
        y = np.tile(seen.reshape(n,-1),(2,1))
        self.counts,votes = self._compare('update',_cpu_update,_cuda_update,self.counts,x,y)
        self.table[:-3] = votes.argmax(2)
        self.trace.update(self.memory)

    def freeze(self):
        self.frozen = True
        for a in (self.memory,self.table,self.counts):
            a.setflags(write=False)
        return sha256(self.table.tobytes()+self.memory.tobytes()).hexdigest()
