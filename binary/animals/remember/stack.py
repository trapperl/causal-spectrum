# Stacked spectral swap rule (prototype, ordinary decimals; whole-number version later).
# Each layer: whiten every part, then keep only directions the parts SHARE (eigenvalue > 1 of the part-by-context table),
# i.e. differences in one part that change what is expected in the others. Differences that change nothing elsewhere are dropped.
import numpy as np,sys,time
mode=sys.argv[1];SC='scr' in sys.argv;KEEP=[(8,28),(16,72),(32,150),(64,220)]
def cells(n):return [(y,x) for y in range(n) for x in range(n)]
def up(M,X,upto=4):
    Z=X.reshape(-1,64,64).astype(np.float32)-M['mean'];n=8;z=[Z[:,y*8:y*8+8,x*8:x*8+8].reshape(len(Z),-1)@M[f'W0_{y}_{x}'] for y,x in cells(8)]
    for l in range(1,4):
        h=n//2;z=[np.concatenate([z[(2*y+a)*n+2*x+b] for a in(0,1) for b in(0,1)],1)@M[f'W{l}_{y}_{x}'] for y,x in cells(h)];n=h
    return z[0]
def down(M,t):
    z=[t];n=1
    for l in(3,2,1):
        q=[None]*(4*n*n)
        for i,(y,x) in enumerate(cells(n)):
            c=z[i]@M[f'D{l}_{y}_{x}'];k=c.shape[1]//4
            for j,(a,b) in enumerate(((0,0),(0,1),(1,0),(1,1))):q[(2*y+a)*2*n+2*x+b]=c[:,j*k:j*k+k]
        z=q;n*=2
    o=np.zeros((len(t),64,64),np.float32)
    for i,(y,x) in enumerate(cells(8)):o[:,y*8:y*8+8,x*8:x*8+8]=(z[i]@M[f'D0_{y}_{x}']).reshape(-1,8,8)
    return o+M['mean']
def eig(Z,k):
    v,V=np.linalg.eigh(Z.T@Z/len(Z));v=np.maximum(v[::-1][:k],1e-3);V=V[:,::-1][:,:k];return V/np.sqrt(v),(V*np.sqrt(v)).T,v
if mode=='learn':
    t0=time.time();X=np.fromfile('../faces/train.x',np.uint8).reshape(-1,64,64);y=np.fromfile('../faces/train.y',np.uint8);X=np.concatenate([X,X[:,:,::-1]]);y=np.r_[y,y];g=np.random.default_rng(5)
    M={'mean':X.mean(0).astype(np.float32)};Z=X.astype(np.float32)-M['mean'];n=8;z=[]
    for r,c in cells(8):
        a=Z[:,r*8:r*8+8,c*8:c*8+8].reshape(len(Z),-1);W,D,_=eig(a,KEEP[0][1]);M[f'W0_{r}_{c}'],M[f'D0_{r}_{c}']=W,D;z.append(a@W)
    for l in range(1,4):
        h=n//2;q=[]
        for r,c in cells(h):
            p=[z[(2*r+a)*n+2*c+b] for a in(0,1) for b in(0,1)]
            if SC:p=[u[g.permutation(len(u))] for u in p] # broken copy: parts from different animals, so nothing is really shared
            a=np.concatenate(p,1);W,D,v=eig(a,KEEP[l][1]);M[f'W{l}_{r}_{c}'],M[f'D{l}_{r}_{c}']=W,D
            if SC:a=np.concatenate([z[(2*r+i)*n+2*c+j] for i in(0,1) for j in(0,1)],1)
            q.append(a@W)
        print('layer',l,'parts',h*h,'kept',KEEP[l][1],'of',a.shape[1],'| sharing strength, strongest %.2f weakest kept %.2f (1 = shares nothing)'%(v[0],v[-1]));z=q;n=h
    T=z[0];d=40
    # kinds of whole face, per name: begin with many small groups, merge two whenever one shared description explains both better
    from math import lgamma
    def fold(S,nn,mu):  # evidence of a group under one gaussian description (normal-inverse-wishart)
        nu=d+2+np.asarray(nn);C=S-np.einsum('...i,...j->...ij',mu,mu)*np.asarray(nn)[...,None,None];k0=.05;A=np.eye(d)*(d+2)*.5+C+np.einsum('...i,...j->...ij',mu,mu)*(k0*np.asarray(nn)/(k0+np.asarray(nn)))[...,None,None]
        lg=np.array([sum(lgamma((v-i)/2)-lgamma((d+2-i)/2) for i in range(d)) for v in np.ravel(nu)]).reshape(np.shape(nu))
        return lg-nu/2*np.linalg.slogdet(A)[1]+(d+2)/2*d*np.log((d+2)*.5)+d/2*np.log(k0/(k0+np.asarray(nn)))-np.asarray(nn)*d/2*np.log(np.pi)
    ks=[];
    for c in range(3):
        t=T[y==c];gr=[np.arange(len(t))]
        while max(map(len,gr))>60:
            nx=[]
            for i in gr:
                if len(i)<=60:nx.append(i);continue
                a=t[i,:d]-t[i,:d].mean(0);u,s,vt=np.linalg.svd(a,full_matrices=False);p=a@vt[0];m=np.median(p);nx+=[i[p<=m],i[p>m]]
            gr=nx
        s0=len(gr);N=np.array([len(i) for i in gr],float);S=np.stack([t[i,:d].T@t[i,:d] for i in gr]).astype(float);mu=np.stack([t[i,:d].mean(0) for i in gr]).astype(float);e=fold(S,N,mu)
        def row(i):
            nn=N+N[i];return fold(S+S[i],nn,(mu*N[:,None]+mu[i]*N[i])/nn[:,None])-e-e[i]
        G=np.stack([row(i) for i in range(s0)]);np.fill_diagonal(G,-np.inf);al=np.ones(s0,bool)
        while al.sum()>1:
            i,j=np.unravel_index(G.argmax(),G.shape)
            if G[i,j]<=0:break
            mu[i]=(mu[i]*N[i]+mu[j]*N[j])/(N[i]+N[j]);N[i]+=N[j];S[i]+=S[j];gr[i]=np.r_[gr[i],gr[j]];al[j]=False;e[i]=fold(S[i],N[i],mu[i]);w=row(i);w[~al]=-np.inf;w[i]=-np.inf;G[i]=w;G[:,i]=w;G[j]=-np.inf;G[:,j]=-np.inf
        kk=[gr[i] for i in np.where(al)[0]];print(('cat','dog','wild')[c],s0,'small groups ->',len(kk),'kinds of face, sizes',sorted(map(len,kk))[::-1][:8])
        Cc=np.cov(t.T)
        for i in kk:
            a=len(i)/(len(i)+150);ks.append((c,len(i)/len(t),t[i].mean(0),a*np.cov(t[i].T)+(1-a)*Cc*.6))
    M['kc']=np.array([k[0] for k in ks]);M['kp']=np.array([k[1] for k in ks],np.float32);M['km']=np.stack([k[2] for k in ks]).astype(np.float32);M['kL']=np.stack([np.linalg.cholesky(k[3]+1e-4*np.eye(T.shape[1])) for k in ks]).astype(np.float16)
    np.savez(sys.argv[2],**M);print('memory %.1f MB, %.0fs'%(sum(v.nbytes for v in M.values())/1e6,time.time()-t0))
else:
    M=dict(np.load(sys.argv[2]));L=M['kL'].astype(np.float32)
    if mode=='name':
        X=np.fromfile('../faces/dev.x',np.uint8);y=np.fromfile('../faces/dev.y',np.uint8);t=up(M,X);r=down(M,t);X=X.reshape(-1,64,64)
        s=np.stack([np.log(p)-np.log(np.diag(l)).sum()-.5*(np.linalg.solve(l.astype(float),(t-m).T.astype(float))**2).sum(0) for p,m,l in zip(M['kp'],M['km'],L)],1);sc=np.stack([np.logaddexp.reduce(s[:,M['kc']==c],1) for c in range(3)],1);p=sc.argmax(1)
        print('named %d of %d'%((p==y).sum(),len(y)),[f'{(p[y==c]==c).sum()}/{(y==c).sum()}' for c in range(3)],'| remembers %.0f%% of what a new photo looks like'%(100*(1-((r-X)**2).sum()/((X-M['mean'])**2).sum())))
        o=np.concatenate([X[:8],np.clip(r[:8],0,255)]).astype(np.uint8)
        from PIL import Image;Image.fromarray(o.reshape(2,8,64,64).transpose(0,2,1,3).reshape(128,512)).resize((1024,256)).save(sys.argv[3])
    else:
        E=16;g=np.random.default_rng(3);o=[]
        for c in range(3):
            i=np.where(M['kc']==c)[0];k=g.choice(i,E,p=M['kp'][i]/M['kp'][i].sum());o.append(down(M,np.stack([M['km'][j]+.8*L[j]@g.standard_normal(L.shape[1]) for j in k]).astype(np.float32)))
        o=np.clip(np.concatenate(o),0,255).astype(np.uint8);np.repeat(o[:,None],4,1).tofile(sys.argv[3])
