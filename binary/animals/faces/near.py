import numpy as np,sys
X=np.fromfile('train.x',np.uint8).reshape(-1,64,64);D=np.fromfile('dev.x',np.uint8).reshape(-1,64,64)
def f(x):
    x=x[:,::2,::2].astype(np.float32)/4+x[:,1::2,::2]/4.+x[:,::2,1::2]/4.+x[:,1::2,1::2]/4.;x=x.reshape(len(x),-1).astype(np.float32);x-=x.mean(1,keepdims=True);return x/np.linalg.norm(x,axis=1,keepdims=True)
T=f(X);print('unseen real photos: closest match %.3f'%(f(D)@T.T).max(1).mean())
for n in sys.argv[1:]:
    a=np.fromfile(n,np.uint8).reshape(-1,4,64,64)[:,3];m=(f(a)@T.T).max(1);print(n,'closest match to a real photo: average %.3f, highest %.3f'%(m.mean(),m.max()))
