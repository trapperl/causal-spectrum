# The name joins "what can happen": every part, at every layer, reports how strongly it points to each name, and the next layer sees those reports.
import numpy as np,sys,time
sys.argv=['x','none'];src=open('stack.py').read().split("if mode=='learn'")[0];exec(src)
t0=time.time();rd=lambda f:np.fromfile('../faces/'+f,np.uint8)
X=rd('train.x').reshape(-1,64,64);y=rd('train.y');X=np.concatenate([X,X[:,:,::-1]]);y=np.r_[y,y];D=rd('dev.x').reshape(-1,64,64);dy=rd('dev.y')
fold=np.r_[np.arange(len(y)//2),np.arange(len(y)//2)]%2   # reports on training photos come from the half that did not include them
def fit(a,yy,sh):
    P=np.cov(a.T);r=[]
    for c in range(3):
        b=a[yy==c];K=(1-sh)*np.cov(b.T)+sh*P+1e-3*np.eye(a.shape[1]);r.append((b.mean(0),np.linalg.inv(K),np.linalg.slogdet(K)[1]))
    return r
def rep(r,a):
    s=np.stack([-.5*(((a-m)@K)*(a-m)).sum(1)-.5*g for m,K,g in r],1);return (s-s.mean(1,keepdims=True)).astype(np.float32)
def score(s,n):
    p=s.argmax(1);print(f'{n:34s} named {(p==dy).sum()} of 900',[int((p[dy==c]==c).sum()) for c in range(3)],'%.0fs'%(time.time()-t0),flush=True)
def report(a,d,sh):
    o=np.zeros((len(a),3),np.float32)
    for f in(0,1):o[fold==f]=rep(fit(a[fold!=f],y[fold!=f],sh),a[fold==f])
    return o,rep(fit(a,y,sh),d)
for lab in ('names in every layer','broken copy'):
    if lab=='broken copy':
        g=np.random.default_rng(1);h=len(y)//2;q=g.permutation(h);y=np.r_[y[:h][q],y[:h][q]]
    mu=X.mean(0).astype(np.float32);n=8;z=[];zd=[]
    for r,c in cells(8):
        a,d=[(Q[:,r*8:r*8+8,c*8:c*8+8].astype(np.float32)-mu[r*8:r*8+8,c*8:c*8+8]).reshape(len(Q),-1) for Q in(X,D)];W,_,_=eig(a,28);z.append(a@W);zd.append(d@W)
    R=[report(a,d,.1) for a,d in zip(z,zd)];score(sum(r[1] for r in R),lab+': 8x8 pieces')
    for l in range(1,4):
        h=n//2;nz,nd,nR=[],[],[]
        for r,c in cells(h):
            ix=[(2*r+a)*n+2*c+b for a in(0,1) for b in(0,1)];a=np.concatenate([z[i] for i in ix],1);d=np.concatenate([zd[i] for i in ix],1);W,_,_=eig(a,KEEP[l][1]);a=a@W;d=d@W;nz.append(a);nd.append(d)
            ra=np.concatenate([R[i][0] for i in ix],1);rb=np.concatenate([R[i][1] for i in ix],1);s=ra.std(0)+1e-6
            nR.append(report(np.concatenate([a,ra/s],1),np.concatenate([d,rb/s],1),.1))
        z,zd,R,n=nz,nd,nR,h;score(sum(r[1] for r in R),lab+f': {64//n}x{64//n} parts')
    if lab=='broken copy':break
