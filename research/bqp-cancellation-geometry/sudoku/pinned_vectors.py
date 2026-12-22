"""Exact scalar checks for the tapered vector construction. No SDP solver."""
from fractions import Fraction as F


def taper(degree=11, radius=7, depth=64):
    """Return the residual eigenvalue bound and the rational layer data."""
    if not 2 <= degree <= 11 or radius < 1 or depth < 2:
        raise ValueError("invalid parameters")
    # Use a full degree-11 neighborhood for any smaller input degree too.
    total = sum(F(10, 9)**i for i in range(radius))
    norm = 1 + F(11, 9)*total
    slack = 1 - norm/(F(4, 3)*total)
    layers = []
    for j in range(depth+1):
        t = F(j, depth)
        layers.append(((1-t*t)/(1+t*t), 2*t/(1+t*t)))
    assert layers[0] == (1, 0) and layers[-1] == (0, 1)
    assert all(a*a+b*b == 1 for a, b in layers)
    target = F(-1, 2)
    outer = target/layers[-2][1]
    residual = slack - degree*abs(outer-target)
    if residual <= 0:
        raise ValueError("insufficient positive definite margin")
    correlations = []
    for j, ((a, b), (c, d)) in enumerate(zip(layers, layers[1:])):
        w = target if j < depth-1 else outer
        u = (target-b*d*w)/(a*c) if a*c else 0
        assert -1 <= u <= 1 and -1 <= w <= 1
        assert a*c*u + b*d*w == target
        correlations.append((u, w))
    return slack, residual, layers, correlations


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    gap, residual, layers, dots = taper()
    print("Gram slack", gap, "remaining", residual)
    print("Checked", len(layers), "unit coefficient pairs and", len(dots), "edge equations")
    print("Lowest inner dot", min(u for u, w in dots), "outer seam", dots[-1][1])
    try:
        taper(depth=4)
    except ValueError:
        print("Rejected a transition with insufficient slack")
    else:
        raise AssertionError("missing margin check")
