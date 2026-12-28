import numpy as np
z=np.load('../afhq/gray64.npz');x,y,s=z['x'],z['y'],z['s'];g=np.random.default_rng(11);i=g.permutation(np.where(s==0)[0]);d=i[:900];t=i[900:]
for n,k in(('train',t),('dev',d)): x[k].tofile(n+'.x');y[k].astype(np.uint8).tofile(n+'.y');print(n,np.bincount(y[k]))
