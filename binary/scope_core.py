"""CPU experiments 101+. Learn from observed transitions and return a 099 graph."""
import numpy as np

import extend_inputs as grid
import reach_branch as branch


def fit(x,y,seed,first=True):
    """Either use 099 as-is or ask the supplied action first. No stride is supplied."""
    if not first:
        return branch.learn(x,y,seed)
    command = x[:,grid.CMD]
    if set(np.unique(command))!={0,1}:
        raise ValueError('Both commands are required')
    nodes,roots = [],[]
    for bit in (0,1):
        keep = command==bit
        root,sub = branch.learn(x[keep],y[keep],seed)
        offset = len(nodes)
        roots.append(root+offset if root>=3 else root)
        for address,*children in sub.tolist():
            nodes.append([address,*[c+offset if c>=3 else c for c in children]])
    nodes.append([grid.CMD,*roots,0])   # The unused third branch is unreachable.
    if len(nodes)+2>65535:
        raise ValueError('Graph too large')
    return len(nodes)+2,np.array(nodes,dtype='<u2')
