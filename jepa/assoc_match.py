"""Content-only association. Query labels and future data have no role in the match."""
import numpy as np

from .active_policy import THRESHOLD

METHODS = ('phase','plane','magnitude','angular','mean','pixel')
FIELDS = ('basis','moments','mean','pixel_basis','pixel_moments','pixel_mean')


def terms(old_basis,old_moment,new_basis,new_moment,m):
    """Batched form of assoc_features.compare at order m."""
    cross = np.swapaxes(new_basis,0,1) @ old_basis
    overlap = np.clip(np.sum(cross**2,axis=(1,2))/2,0.,1.)
    u,s,vt = np.linalg.svd(cross)
    q = u @ vt
    reflected = np.linalg.det(q)<0.
    first = q[:,0,0]+1j*q[:,0,1]
    b = np.where(reflected,np.conj(new_moment),new_moment)*first**m
    agreement = (old_moment*b.conj()).real
    agreement[s[:,-1]<1.e-12]=0.
    return overlap, agreement


def scores(gallery,query):
    """Score an anonymous query against every stored key without accessing identifiers."""
    m=int(query['count'])
    n=len(gallery['basis'])
    if m<3 or m>16:
        return {name:np.zeros(n) for name in METHODS}
    j=m-3
    a,b=gallery['moments'][:,j],query['moments'][j]
    p,alignment=terms(gallery['basis'],a,query['basis'],b,m)
    v,angles=terms(gallery['pixel_basis'],gallery['pixel_moments'][:,j],
                   query['pixel_basis'],query['pixel_moments'][j],m)
    old,latest=gallery['mean'],query['mean']
    denominator=np.linalg.norm(old,axis=1)*np.linalg.norm(latest)
    mean=(old @ latest)/np.maximum(denominator,1.e-15)
    magnitude=np.abs(a)*abs(b)
    return dict(phase=p*alignment,plane=p,magnitude=p*magnitude,
                angular=magnitude,mean=mean,pixel=v*angles)


def rank(tokens,values):
    """Keep the best view of each item and reject ambiguous maxima."""
    v=np.asarray(values,dtype=float)
    if not len(v) or len(v)!=len(tokens) or not np.isfinite(v).all():
        raise ValueError('Need one finite score per key')
    best=float(v.max())
    winners=set(np.asarray(tokens)[np.abs(v-best)<=1.e-12].tolist())
    return str(next(iter(winners))) if len(winners)==1 else None,best


def pick_threshold(values,hits):
    """Choose the highest midpoint that maximizes link utility, permitting no links."""
    scores=np.asarray(values,dtype=float)
    if not len(scores) or len(scores)!=len(hits) or not np.isfinite(scores).all():
        raise ValueError('Need finite calibration scores and utilities')
    u=np.unique(scores)
    cuts=np.r_[np.nextafter(u[0],-np.inf),.5*(u[1:]+u[:-1]),np.nextafter(u[-1],np.inf)]
    utility=(scores[None,:]>=cuts[:,None])@np.asarray(hits,dtype=int)
    return float(cuts[np.flatnonzero(utility==utility.max())[-1]])


def search(gallery,query):
    current=scores(gallery,query)
    ranked={name:rank(gallery['tokens'],values) for name,values in current.items()}
    return dict(count=int(query['count']),strength=float(query['strength']),
                rankings=ranked)


def eligible(result):
    return result['strength']>=THRESHOLD and 3<=result['count']<=16


def match(result,method,cut):
    token,similarity=result['rankings'][method]
    if eligible(result) and similarity>=cut:
        return token
    return None
