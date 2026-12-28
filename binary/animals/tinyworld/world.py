# Astra's smallest test that could prove the idea wrong.
# Hidden state: bits a b c d, plus a nuisance n. Observation = 48 numbers.
#  - different looks, same consequences: each observation carries one of 8 big random "textures" that change nothing
#  - similar looks, different consequences: bit c is drawn very faintly
#  - nuisance: n is drawn loudly and matches a^b 90% of the time in training, the opposite 90% at test
#  - only after two ordered actions: d shows only after actions 2 then 3 (and inverted after 3 then 2, never trained)
#  - visible only jointly: action 0 lights the lamp when a XOR b
# Four arms, same networks and size: JEPA; JEPA + direct prediction of outcomes; JEPA + contextual grouping (your rule); JEPA + shuffled grouping.
import torch,torch.nn as nn,torch.nn.functional as F,json,sys,time
dev='cuda';D=48;Z=16
def lamp(s,q):
    a,b,c,d=s.unbind(-1);k1,k2=q//5,q%5  # q = k1*5+k2, k2==4 means single action k1
    single=[a^b,c,a,b]
    out=torch.stack(single,-1).gather(-1,torch.where(k2==4,k1,k2).clamp(max=3)[:,None])[:,0]
    out=torch.where((k1==2)&(k2==3),d,out);out=torch.where((k1==3)&(k2==2),1-d,out);return out
SINGLE=[k*5+4 for k in range(4)];PAIRS=[a*5+b for a in range(4) for b in range(4)];WITHHELD=[3*5+2];TRAINQ=[q for q in SINGLE+PAIRS if q not in WITHHELD];ALLQ=SINGLE+PAIRS
class W:
    def __init__(s,seed):
        g=torch.Generator().manual_seed(seed);r=lambda *x:torch.randn(*x,generator=g)
        s.pos={k:torch.randperm(D,generator=g)[:4] for k in 'abcdn'};s.tex=2*r(8,D)/D**.5*D**.5/3;s.amp={'a':1.,'b':1.,'c':.15,'d':1.,'n':2.5}
    def render(s,bits,n,var,gen):
        B=len(n);x=torch.zeros(B,D)
        for i,k in enumerate('abcd'):x[:,s.pos[k]]+=s.amp[k]*(2*bits[:,i:i+1].float()-1)
        x[:,s.pos['n']]+=s.amp['n']*(2*n[:,None].float()-1);x+=s.tex[var]+.1*torch.randn(B,D,generator=gen);return x
    def batch(s,B,gen,variants,corr):
        bits=torch.randint(0,2,(B,4),generator=gen);ab=bits[:,0]^bits[:,1];flip=(torch.rand(B,generator=gen)>corr).long();n=ab^flip
        var=variants[torch.randint(0,len(variants),(B,),generator=gen)];return bits,s.render(bits,n,var,gen)
    def future(s,L,gen,variants):
        B=len(L);n=torch.randint(0,2,(B,),generator=gen);var=variants[torch.randint(0,len(variants),(B,),generator=gen)];return s.render(L[:,None].repeat(1,4),n,var,gen)
def enc():return nn.Sequential(nn.Linear(D,256),nn.Tanh(),nn.Linear(256,256),nn.Tanh(),nn.Linear(256,Z))
class M(nn.Module):
    def __init__(s):
        super().__init__();s.f=enc();s.t=enc();s.t.load_state_dict(s.f.state_dict());[p.requires_grad_(False) for p in s.t.parameters()]
        s.qe=nn.Embedding(20,32);s.g=nn.Sequential(nn.Linear(Z+32,128),nn.Tanh(),nn.Linear(128,Z));s.aux=nn.Linear(Z,20)
def run(arm,seed,steps=2000,B=256):
    torch.manual_seed(seed);w=W(1000+seed);gen=torch.Generator().manual_seed(seed);m=M().to(dev);opt=torch.optim.Adam([p for p in m.parameters() if p.requires_grad],1e-3)
    trv=torch.arange(6);tq=torch.tensor(TRAINQ);cks={}
    for st in range(1,steps+1):
        bits,x=w.batch(B,gen,trv,.9);q=tq[torch.randint(0,len(tq),(B,),generator=gen)];L=lamp(bits,q);xf=w.future(L,gen,trv)
        bits,x,q,xf=bits.to(dev),x.to(dev),q.to(dev),xf.to(dev)
        z=m.f(x);zn=F.normalize(z,dim=1);p=F.normalize(m.g(torch.cat([zn,m.qe(q)],1)),dim=1)
        with torch.no_grad():tg=F.normalize(m.t(xf),dim=1)
        loss=((p-tg)**2).sum(1).mean()+.5*F.relu(1-z.std(0)).mean()   # anti-collapse, same for every arm
        if arm!='jepa':
            O=torch.stack([lamp(bits,torch.full((B,),qq,device=dev)) for qq in TRAINQ],1).float()  # all observed outcomes of each history
            if arm=='direct':loss=loss+F.binary_cross_entropy_with_logits(m.aux(zn)[:,tq.to(dev)],O)
            else:
                if arm=='shuffled':O=O[torch.randperm(B,device=dev)]   # same groups and sizes, attached to the wrong histories
                # swap rule, weighted: two histories are alike to the degree they share outcomes, rarer shared outcomes count more
                c1=O.sum(0,keepdim=True);c0=B-c1;Wt=O/c1.clamp(min=1)@O.T+(1-O)/c0.clamp(min=1)@(1-O).T
                r=Wt.sum(1,keepdim=True);K=Wt/torch.sqrt(r*r.T);u=torch.sqrt(r/r.sum());K=K-u@u.T  # remove the constant mode
                zc=zn-zn.mean(0);Cv=zc.T@zc/B+1e-3*torch.eye(Z,device=dev);Wh=torch.linalg.cholesky(torch.linalg.inv(Cv));y=zc@Wh  # whiten
                loss=loss-torch.trace(y.T@(K*B)@y)/B/Z
        opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            for a,b in zip(m.t.parameters(),m.f.parameters()):a.mul_(.99).add_(.01*b)
        if st in(100,500,steps):cks[st]=probe(m,w,seed)
    return cks
def probe(m,w,seed):
    g=torch.Generator().manual_seed(seed+77);trv,tev=torch.arange(6),torch.arange(6,8)
    def rep(x):
        with torch.no_grad():return F.normalize(m.f(x.to(dev)),dim=1)
    NP=64;bits,x=w.batch(NP,g,trv,.9);R=rep(x);heads={}
    for qq in ALLQ:   # identical small readout for every arm, trained on frozen representations
        y=lamp(bits,torch.full((NP,),qq)).float().to(dev);h=nn.Linear(Z,1).to(dev);o=torch.optim.Adam(h.parameters(),.05)
        for _ in range(300):o.zero_grad();F.binary_cross_entropy_with_logits(h(R)[:,0],y).backward();o.step()
        heads[qq]=h
    res={}
    for name,v,corr,qs in(('seen looks',trv,.9,TRAINQ),('new looks',tev,.9,TRAINQ),('nuisance reversed',trv,.1,TRAINQ),('never-trained 3-then-2',trv,.9,WITHHELD),('a xor b, reversed nuisance',trv,.1,[4]),('faint c',trv,.9,[9]),('d after 2-then-3',trv,.9,[13])):
        bits,x=w.batch(4096,g,v,corr);R=rep(x);acc=[]
        for qq in qs:
            y=lamp(bits,torch.full((4096,),qq)).to(dev);acc.append(((heads[qq](R)[:,0]>0).long()==y).float().mean().item())
        res[name]=round(100*sum(acc)/len(acc),2)
    return res
if __name__=='__main__':
    arm=sys.argv[1];seeds=[int(x) for x in sys.argv[2].split(',')];t=time.time();out={s:run(arm,s) for s in seeds}
    json.dump(out,open(f'{arm}.json','w'));print(arm,'%.0fs'%(time.time()-t),flush=True)
