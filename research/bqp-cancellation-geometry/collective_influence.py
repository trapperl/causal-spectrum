"""Rational certificates from averages of ordered projection subchains.

Signs are 1-2p before any output complement. A caller supplying a mean
interval must enclose the actual mean, not the sign of one sampled subchain.
"""
from fractions import Fraction as F
from math import comb, prod
from bqp_experiment_v5 import BudgetExceeded, normalize
from gate_scores import Network, Scalars
from influence_space import compile_actions, verdict


def decision(low, high, flip=False):
    low,high = max(F(-1),low),min(F(1),high)
    if low>high:
        raise ArithmeticError('empty sign interval')
    if flip:
        low,high = -high,-low
    lo,hi = (1-high)/2,(1-low)/2
    return dict(lower=lo,upper=hi,label=verdict(lo,hi))


def from_mean(low,high,rate,flip=False):
    """Invert the disk bound. rate is the largest independent skip probability."""
    a,b,r = map(F,(low,high,rate))
    if not -1<=a<=b<=1 or not 0<=r<1:
        raise ValueError('invalid mean range or skip rate')
    return decision((a-r)/(1-r*a),(b+r)/(1+r*b),flip)


class MeanNetwork(Network):
    def averaged_test(self,op,rate):
        # Local filter (I-Q)+rate*Q. Clearing its dyadic denominator keeps
        # all contraction tables integral. Selector bits are shared as before.
        frame,test,side,bit = self.reader.ops[op]
        for g in frame:
            self.gate(g)
        q = self.wires[test[1]]
        n,d = rate.numerator,rate.denominator
        self.power += 2*(d.bit_length()-1)
        if side is None:
            self.add(*self.compose([q],lambda x:n if x else d))
        else:
            if side not in self.sides:
                self.sides[side] = self.new()
                self.power += 2
            self.add(*self.compose([q,self.bit(self.sides[side])],
                                   lambda x,y:n if x and y==bit else d))
        for g in reversed(frame):
            self.gate(g)


def solve(circuit,output=0,*,rate=F(1,4),width_cap=14,work_cap=5000000):
    """Single aggregate contraction, with scalar or per-occurrence dyadic rates."""
    mode,flip,_,_,ops,ids = compile_actions(normalize(circuit,output,0),output)
    if mode!='masked':
        return dict(decision(-F(1),F(1)),reason='requires projection chain')
    rates = list(map(F,rate)) if isinstance(rate,(list,tuple)) else [F(rate)]*len(ids)
    if len(rates)!=len(ids) or any(not 0<=r<1 or r.denominator&(r.denominator-1)
                                   for r in rates):
        raise ValueError('one dyadic skip rate in [0,1) per projection required')
    reader = Scalars(ops,width_cap,work_cap)
    net = MeanNetwork(reader)
    for op,r in zip(ids,rates):
        net.averaged_test(op,r)
    try:
        mean = net.close()
        ans = from_mean(mean,mean,max(rates,default=F(0)),flip)
        ans.update(mean=mean,reason='aggregate')
    except BudgetExceeded as exc:
        ans = dict(decision(-F(1),F(1)),reason=str(exc))
    ans.update(peak=reader.peak,work=reader.work,actions=len(ids))
    return ans


def plan(m, nodes=None, tail=F(1,32)):
    """Weighted means by retained length. Discard a certified small tail.

    Returns a tuple of coefficients indexed by length, an unconditional
    error radius and the l1 norm of the retained coefficients.
    """
    if type(m)!=int or m<1 or not 0<=tail<1:
        raise ValueError('positive chain length and a tail budget in [0,1) required')
    if nodes is None:
        k = max(3,(m-1).bit_length())
        nodes = [1-F(3*j,k*(k+1)) for j in range(1,k+1)]
    r = tuple(map(F,nodes))
    if not r or len(set(r))!=len(r) or any(not 0<x<1 for x in r):
        raise ValueError('distinct skip rates strictly between zero and one required')
    weights = [F(0)]*(m+1)
    for x in r:
        c = (1-x*x)*prod(y*(1-x*y)/(y-x) for y in r if y!=x)
        # Explicit binomial numerator with a common denominator for this rate.
        a,b = x.numerator,x.denominator
        term = a**m
        scale = c/b**m
        for j in range(m+1):
            weights[j] += scale*term
            term = term*(m-j)*(b-a)//((j+1)*a)
    discarded = F(0)
    while len(weights)>1 and discarded+abs(weights[-1])<=tail:
        discarded += abs(weights.pop())
    return tuple(weights),prod(r)+discarded,sum(map(abs,weights))


def from_statistic(plan_data,low,high,flip=False):
    """Use a single interval for the signed, weighted statistic."""
    _,error,_ = plan_data
    if low>high:
        raise ValueError('reversed interval')
    return decision(F(low)-error,F(high)+error,flip)


def rotation_means(m,limit,numerator,denominator):
    """Exact mean signs for plane lines turning by 2*atan(numerator/denominator).

    The rotation is rational. Sum over all subset sizes in the moving frame,
    then divide by the number of subsets. No trigonometric evaluations.
    """
    if not 0<=limit<=m or denominator<=0:
        raise ValueError('invalid size or denominator')
    a,b = numerator,denominator
    c,s,d = b*b-a*a,2*a*b,b*b+a*a
    co,si = 1,0
    sums = [(1,0)]+[(0,0)]*limit
    for i in range(1,m+1):
        co,si = c*co-s*si,s*co+c*si
        for j in range(min(i,limit),-1,-1):
            x,y = sums[j]
            u,v = sums[j-1] if j else (0,0)
            sums[j] = (c*(x+u)+s*(y+v),c*y-s*x)
    den = d**(2*m)
    return [F(co*x-si*y,den*comb(m,j)) for j,(x,y) in enumerate(sums)]
