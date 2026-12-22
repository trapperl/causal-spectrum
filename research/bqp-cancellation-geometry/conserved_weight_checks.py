"""Reproduce the promised miss and test the gate-only conservation certificate."""
import argparse
from fractions import Fraction
from importlib import import_module
from pathlib import Path
from random import Random
import json

import numpy as np

from bqp_experiment_v5 import BudgetExceeded, reference
from cancellation_geometry_v42 import Unsupported
from conserved_weight import solve


def witness():
    problem = json.loads(Path(__file__).with_name("conserved_weight_witness.json").read_text())
    assert problem["output"]==problem["initial"]==0
    return [tuple(g) for g in problem["gates"]]


def generate(n, depth, seed):
    rng = Random(seed)
    gates = [('H',i) for i in range(n,3*n)]
    gates.extend(('CCX',n+2*i,n+2*i+1,i) for i in range(n))
    for _ in range(depth):
        control,a,b = rng.sample(range(n),3)
        gates.extend([('CX',a,b),('CCX',control,b,a),('CX',a,b)])
    return gates


def enumerate_suffix(gates,n):
    """Independently execute each primitive on all data inputs with integer weights."""
    assert gates[:3*n]==generate(n,0,0)
    strings = np.arange(1<<n,dtype=np.uint32)
    image = strings.copy()
    for name,*wires in gates[3*n:]:
        controls = sum(1 << q for q in wires[:-1])
        assert name in ('X','CX','CCX') and max(wires)<n
        image ^= ((image & controls)==controls).astype(np.uint32) << wires[-1]
    accepted = strings[image & 1 != 0]
    counts = [0]*(n+1)
    for word in accepted:
        counts[int(word).bit_count()] += 1
    return Fraction(sum(count*3**(n-k) for k,count in enumerate(counts)),4**n)


def controls(gates):
    assert gates==generate(20,120,411)
    assert len(gates)==420
    assert enumerate_suffix(gates,20)==Fraction(1,4)
    print("All 1,048,576 weighted data inputs give P=1/4.")
    for n in (3,4):
        for seed in range(8):
            small = generate(n,6,seed)
            for flip in (False,True):
                test = small+([('X',0)] if flip else [])
                cert = solve(test)
                assert cert.lower==cert.upper==reference(test)[0]
    corrupted = generate(3,0,0)+[('CX',1,0)]
    assert reference(corrupted)[0]==Fraction(3,8)
    for test in (corrupted, [('H',3),('H',4),('CCX',3,4,0),('X',3)]):
        try:
            solve(test)
        except Unsupported:
            continue
        raise AssertionError("invalid conservation certificate")
    for suffix,expected in (([],Fraction(1,4)),([('X',0)],Fraction(3,4))):
        cert = solve(gates+suffix)
        assert cert.lower==cert.upper==expected
    print("32 independent small statevectors, two refusal controls and both 60-wire labels passed.")


def special_readers(gates):
    from cancellation_geometry_v44 import phase_blocks
    assert not list(phase_blocks(gates,0))
    rounds = (42,43,44,45,46,47,51,59,60,61,62,63,64,65,66)
    readers = [f'cancellation_geometry_v{r}' for r in rounds] + [
        'aligned_branch_decision','quartic_readout','supported_quadratic',
        'complementary_chain','pinned_quadratic','zero_guard_chain',
        'multiple_zero_guards','shared_guard_forms']
    for name in readers:
        try:
            import_module(name).solve(gates,0)
        except Unsupported as error:
            print(name, str(error))
        else:
            raise AssertionError(f"{name} accepted this input")


def legacy(gates):
    import bqp_experiment_v5 as engine
    from bqp_modular_experiment import modular_certificate
    for fn in (engine.reference,engine.decision_diagram,engine.tensor,engine.polynomial_gap,
               engine.gap_certificate,modular_certificate,engine.pauli,engine.quotient,engine.hybrid):
        try:
            fn(gates,0,0)
        except BudgetExceeded as error:
            print(fn.__name__,str(error),flush=True)
        else:
            raise AssertionError(f"{fn.__name__} supplied an answer")
    assert engine.reflection_certificate(gates)[0]==(0,1)


def portfolio(gates):
    from cancellation_geometry_v75 import decide
    cert = decide(gates,0,0)
    print(cert,flush=True)
    assert cert.label=="UNRESOLVED" and cert.lower<=Fraction(1,3) and cert.upper>=Fraction(2,3)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode",choices=("check","readers","legacy","portfolio"),default="check",nargs="?")
    args = parser.parse_args()
    {"check":controls,"readers":special_readers,"legacy":legacy,"portfolio":portfolio}[args.mode](witness())
