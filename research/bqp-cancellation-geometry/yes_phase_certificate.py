"""Counterexamples to bounded-weight, low-degree phase lower certificates on fair seeds."""
from fractions import Fraction


def gated_coins(order, columns, blocks):
    """Prepare independent fair seeds; reject exactly when all block polynomials equal one."""
    if any(type(v) is not int for v in (order, columns, blocks)) or min(order,blocks)<2 or columns<1:
        raise ValueError('integer order and blocks at least two, positive columns required')
    seeds = blocks*columns*order
    gates = [('H',q) for q in range(seeds)]
    next_wire = seeds+blocks
    for i in range(blocks):
        for j in range(columns):
            start = (i*columns+j)*order
            product = start
            for t in range(1,order):
                target = seeds+i if t==order-1 else next_wire
                if t!=order-1:
                    next_wire += 1
                gates.append(('CCX',product,start+t,target))
                product = target
    result = seeds
    for i in range(1,blocks):
        gates.append(('CCX',result,seeds+i,next_wire))
        result = next_wire
        next_wire += 1
    gates.append(('X',result))
    return gates,result


def block_bias(order, columns):
    """Uniform mean of (-1)**g for one block of disjoint AND monomials."""
    return (1-Fraction(2,1 << order))**columns


def acceptance(order,columns,blocks):
    return 1-((1-block_bias(order,columns))/2)**blocks
